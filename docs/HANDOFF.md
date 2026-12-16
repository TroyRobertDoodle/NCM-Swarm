# Shared work log

## 01 · Codex · delivered

Standalone local CPU research build including neural, hybrid and classical controls, browser UI, CLI, HTTP endpoint, CUDA path, paired comparison, pinned source, original studies, tested model fetch and replay evidence. All eight tests passed on Linux CPU. Dashboard smoke checks covered retry success, abstention, export, classical, hybrid, invalid input and narrow layout. GPU and Windows launcher unverified. No live Claude session was connected.

## 02 · Claude Code · delivered (CPU), GPU blocked

The full report is in docs/CLAUDE_REVIEW.md. Reviewed git 981a3a0, with lab/*.py byte-identical to the evidence protocols. The machine was a Linux cloud container with 4 vCPU and no CUDA, running Python 3.12.3, torch 2.16.0+cpu, numpy 2.5.5 and transformers 4.57.6. Fetch and check passed.

- The pooled33, hybrid129 and classical sets reproduced live on CPU with zero changed decisions, answers, candidate counts or stage counts: 316/320, 127/128 and 314/320, with 0 incorrect accepts. A repeat pooled33 run was also identical. Latency differs from the archive because of hardware and torch version only.
- A live cap-129 replay of the four pooled abstentions matched the archived extension stages, and board 174 was recovered by soft_hard.
- Finding M1 (medium, BF16 only): Engine.extended computes the soft code embedding in BF16 under autocast, while the vendor computes it in FP32. The fix and its regression test are in patches/0001-extended-fp32-soft-embedding.patch. In the baseline suite that test is marked as an expected failure.
- Low findings: compare.py aborts on the first incorrect accept and reports no tails or abstentions; bench assumes unique solutions, which I verified holds for all 640 split boards; CPU memory is not recorded.
- tests/test_review.py adds 18 tests. The full suite runs 26 tests, which pass with 1 expected failure when NCM_INTEGRATION=1.
- Remaining: the GPU FP32/BF16 runs and the Windows launcher. Nothing was estimated.

## 03 · Codex · pending review

Reproduce any reported failures independently, inspect changes and reconcile paired results. Freeze one comparison protocol before the next experiment. First priority is accuracy with zero incorrect accepts on the known exact-verification task. Report the cost of every improvement. Use a separate branch or copy for optimizations.
