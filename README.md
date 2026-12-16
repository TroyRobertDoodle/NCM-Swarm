# NCM-Swarm
Why I Started This Research

I originally began researching NCM Swarm to investigate whether smaller AI models could collectively accomplish computationally demanding tasks more efficiently than larger, resource-intensive language models.

My initial objective was to accelerate long-document summarization by distributing 512-token segments across parallel NCM instances and using a smaller language model to synthesize their outputs.

This concept evolved into Adaptive Parallel Concept Reasoning (APCR), an architecture that dynamically allocates computational resources according to problem difficulty.

My broader goal is to explore whether improvements in AI intelligence and efficiency can be achieved through architectural innovation rather than relying exclusively on increasing model size, hardware requirements, and computational expenditure.

Sudoku serves as the initial controlled environment for validating this hypothesis before expanding into more complex reasoning and real-world applications.
NCM-Swarm | APCR

Adaptive Parallel Concept Reasoning (APCR)

Research Motivation

Modern AI reasoning systems often rely on increasingly large models and computationally expensive inference processes. This research investigates whether intelligent computational allocation, parallel concept generation, and independent verification can improve reasoning efficiency without proportionally increasing model size or computational requirements.

The central hypothesis is that smaller models, operating through an adaptive reasoning architecture, may achieve greater reliability and computational efficiency than conventional fixed-budget inference.

APCR explores an alternative path toward scalable artificial intelligence, emphasizing architectural efficiency rather than brute-force computational expansion.

Architecture

APCR dynamically allocates computational resources rather than applying a fixed inference budget to every problem.

1. Generate an initial prediction.
2. Evaluate the prediction against verification criteria.
3. Generate parallel alternative predictions for unresolved problems.
4. Verify candidate solutions.
5. Accept verified solutions or abstain when the computational budget is exhausted.

Features

* Adaptive parallel inference.
* Dynamic computational allocation.
* Candidate verification and early termination.
* CPU and GPU inference support.
* Local web interface.
* Reproducible benchmarks.
* Experimental evidence and audit trails.

Installation

Windows

1. Install Python 3.12.
2. Download and extract the NCM Lab source files.
3. Open the extracted project folder.
4. Run start_cpu.bat.
5. Allow dependencies and model assets to download.
6. Open http://127.0.0.1:8765 in your browser.

Manual Installation

python -m venv .venv
$P = ".\.venv\Scripts\python.exe"
& $P -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $P -m pip install -r requirements.txt
& $P -m lab fetch
& $P -m lab serve --device cpu

Running Experiments

python -m lab check
python -m unittest discover -s tests -v
python audit.py
python -m lab solve
python -m lab bench --device cpu --cap 33 --out runs/cpu33

Preliminary Research Results

The bundled adaptive neural regression benchmark achieved:

* 316/320 reference matches
* 98.75% benchmark accuracy
* 4 abstentions
* 0 incorrectly accepted solutions

These results represent regression testing on previously scored problems, not independent held-out validation.

Research Objectives

* Reduce computational requirements for AI reasoning.
* Investigate parallel concept-level intelligence.
* Reduce unnecessary model evaluations.
* Improve reliability through independent verification.
* Explore alternatives to conventional model scaling.
* Investigate scalability across increasingly complex reasoning tasks.

Attribution

APCR is an experimental orchestration architecture built upon HazyResearch/NCM. The underlying NCM model remains attributable to its original researchers.

Research Status

Experimental — actively under development. The central hypothesis remains under investigation. Results should not be interpreted as evidence of general-purpose reasoning superiority.

Author

TroyRobertDoodle

APCR — Adaptive Parallel Concept Reasoning