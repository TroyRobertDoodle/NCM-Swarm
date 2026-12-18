# apcr: experimental reasoning framework

"APCR" (Adaptive Parallel Concept Reasoning) is a **working research designation pending terminology review**. It is not a validated method. Every mechanism here has published precedent: adaptive compute, parallel sampling, verification and multi-agent coordination. The literature review is in the research pipeline, item APCR-L1. This package exists to measure, at equal and fully accounted cost, whether combining those mechanisms helps a small local model. NCM (`lab/`) is not used here. It stays a Sudoku regression benchmark and a possible candidate generator.

## Layout

| Module | What it does |
|---|---|
| `models.py` | One interface for every backend: `OllamaModel` (local Qwen), `OpenAICompatModel` (llama.cpp server, vLLM), `ScriptedModel` (deterministic tests). All logical agents share one model object. |
| `budget.py` | `Ledger` records every call: prompt and completion tokens, calls, backend compute time and wall time. Hard limits are checked before a call starts. |
| `domain.py` | The domain interface. A task's gold answer and hidden tests are read only by `Domain.score`, after a strategy has finished; strategies see `Task.public()`. |
| `strategies.py` | Mandatory baselines: `direct`, `sequential_refine`, `independent_sampling` (majority vote). The experimental `apcr` controller has adaptive width, ground-truth-free verification, structured exchange that keeps minority answers, early stop and strict abstention. Each of these can be switched off for ablations. |
| `multi_agent.py` | Debate, disagreement-triggered debate, specialists, critic-solver, hierarchical supervisor and mixture-of-agents, all on the same ledger. Debate controls with the same calls per round: `debate_selfonly` (no peers), `debate_masked` (peers' reasoning with answers removed) and the diagnostic `conformity_probe` (peers' answers replaced by one injected answer). |
| `domains/math` | Fresh seeded problems (6 families, 4 levels) with independently cross-checked answers. Its verifier is an exact `ast`-based evaluator of a model-written check expression (no `eval`). |
| `domains/code` | Original tasks with public (dev) and hidden tests: the 33-task pilot set and a 60-task development set with 20 tasks per difficulty level (rubric in the module docstring); an EvalPlus parser; `verifier_eval`, which reports coverage, precision and false acceptances of the ground-truth-free verifier on stored candidates. Model code runs only in a WSL sandbox (no network, private namespaces, read-only root, Windows drives hidden, resource limits); the domain refuses to run without it. |
| `domains/documents` | Seeded controlled long documents with distant multi-hop questions, superseded facts, contradictions and unanswerable questions. Includes BM25 and context builders. Citations are checked against source sentences. |
| `run.py` | Runs a config task-major across arms. Writes `protocol.json`, `raw.jsonl` and `summary.json`, resumes after interruption, and refuses a changed config. |
| `analyze.py`, `coordination_analysis.py` | Wilson intervals, paired McNemar tests, a Pareto front on mean tokens, matching of each arm to self-consistency at equal measured tokens, error correlation and minority override. |
| `collab_analysis.py` | Collaboration versus extra compute: per-round answer transitions, conformity to the peer plurality, gain over the run's own round-0 plurality, debate against its controls (exact McNemar), and every arm against the strongest-baseline frontier of `stage3_analysis`. |
| `bench_concurrency.py` | Throughput, latency and GPU memory when one loaded model serves 1 to 8 concurrent agents. |

## Run

```sh
python -m unittest tests.test_apcr tests.test_apcr_code tests.test_apcr_documents tests.test_apcr_multi_agent
python -m apcr.run configs/apcr/math-pilot-qwen8b.json --out runs/apcr/math-pilot-1
python -m apcr.analyze runs/apcr/math-pilot-1 --ref sc5
```

## Multi-agent dev run (`configs/apcr/multi-agent-dev-qwen8b.json`, not yet run)

Model calls per task, from the strategy definitions (no budget cap is set; each call is limited to 2048 completion tokens):

| arm | calls per task |
|---|---|
| direct | 1 |
| refine3 | 2 to 4 (stops early once an answer is repeated) |
| sc8 | 8 |
| debate, debate-selfonly, debate-masked, conformity-probe | 9 each (3 agents x 3 rounds) |
| total | 47 to 49 |

`dev_all.jsonl` holds 138 tasks, so the run makes 6,486 to 6,762 calls. Tokens per call are not estimated here; the debate-style prompts grow by up to two 600-character peer excerpts per call. The four debate-style arms share each task's seed, so their round-0 calls have identical prompts and seeds. Analyse with `python -m apcr.collab_analysis runs/apcr/multi-agent-dev-qwen8b`.

## Accounting rules

- Cost comparisons use tokens and calls first.
- Backend compute time (`model_ms`) is comparable only at concurrency 1: concurrent calls overlap, so their summed durations overstate compute. `bench_concurrency` measures by how much.
- Parallel wall-clock speedup is never reported as reduced compute.
- Abstentions count as not correct in accuracy. Selective accuracy and coverage are reported separately, so an arm that abstains is not rewarded for it.
- Pilot configs are exploratory. A confirmatory comparison needs its own frozen protocol: data, seeds, arms, budgets, thresholds and the analysis code, committed before any scoring, as in `docs/PHASE3_PROTOCOL.md`.
