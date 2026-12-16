# Research brief

The original product idea was to split a 100,000-token document across small Next-Concept Model workers, then use a small LLM to turn compact, source-linked outputs into readable prose. The current question is whether diverse parallel candidates and adaptive compute improve accuracy at a useful latency. The released hard Sudoku checkpoint gives us an exact verifier and a repeatable test. It cannot summarize text.

## Current execution

1. Validate the input. Generate one full-depth prediction with the pinned HazyResearch NCM. Its 12 code levels are sequential and the positions within a level are parallel.
2. Check separators, all clues, digits, rows, columns and boxes. A passing solution need not be unique. No reference answer is sent to generation, verification or selection.
3. For neural mode, retry only on failure. Use batches of 4, 4, 8, 16 and 32 with deterministic digit relabeling, row and column permutations within Sudoku groups, band and stack permutations, and possible transposition. Undo each transformation before verification. Use soft code temperature 3.75 through cap 65. At 97 and 129 use 32 more candidates each with varied soft and mixed soft/hard settings respectively.
4. Hybrid mode first tries guided and then unguided minimum-remaining-values search, up to 64 assignments each. Success stops the request. Classical mode uses ascending digit order and 256 assignments. These symbolic contributions are labeled separately.
5. If no answer passes, return a null answer and an explicit abstention. The scheduler adapts width between completed batches. It does not stop a model midway through its hierarchy.

## Decisions from the three archived studies

- Pilot, 72 boards. Single solved 64. Four candidates solved 65. On 66 boards all four succeeded or failed together. Early exit, pruning, branching and adaptive width did not deliver a reliable combined win.
- Diversification, 56 development and 64 test boards. Single 55, plain four 56, full diverse four 59. At the same pruning budget the control scored 55, ranking alone 56, diversity alone 58 and both 57. Leave learned pruning disabled. Prefer different views over repeated near-identical guesses.
- Accuracy search. On 22 prior failures the selected symmetry scheme recovered 17. On two separate 160-board samples the combined single score was 288, cap 9 solved 312, cap 33 solved 316, cap 65 still solved 316 and cap 129 solved 317. Cap 257 added nothing. The historical timing beyond 65 added separate warmed runs. The new benchmark measures actual contiguous requests.
- Hybrid. A composed 320-board replay reached 320/320. The separate live 128-board test reached 127/128. Never present that composed 320/320 as a live evaluation.
- No measured comparison to general LLMs, no measured GPU speedup and no demonstrated general reasoning capability. The earlier single-digit millisecond GPU estimate was an extrapolation. A bounded classical solver remains much faster here.

The pilot, pooled and hybrid lists in history/splits.json cover 640 distinct previously scored IDs. The other 1,360 are outside those lists. Earlier warmups used board 0. Check warmup and development overlap before designing another holdout. These are all portions of one public dataset. A new external distribution is a stronger test.

## Next milestones

1. Reproduce GPU FP32 with unchanged weights, seeds and inputs. Measure BF16 separately. Match decisions against CPU per board. Profile the first pass, retry batches, transfer, inverse transforms and verification. Track tail latency, throughput, GPU memory and aggregate work. Only try compilation or graph capture after measuring the baseline. Report mixed-precision differences and repeat runs.
2. Separate the scheduler from Sudoku-specific operations behind a task adapter for input, candidate views, generation, inversion, verification and scoring. Test a second task that supports a checkable output. For a fair LLM comparison, match prompts, inputs, hardware, budgets and verification rights. Include single NCM, direct LLM, fixed NCM plus LLM, and adaptive NCM plus LLM. Account for network, queueing and decoding separately. Report classical controls where applicable.
3. Explore the original document use case with a separate text checkpoint. The vendored XSum config has a 512-token prefix and 48-token target. The 512 limit is task-specific. At 100,000 tokens this gives a lower bound of 196 chunks with no overhead. Batch them through resident workers. Preserve evidence as document ID, span offsets, claims, quoted support, numbers and uncertainty. Retry conflicting or weakly supported chunks with shifted boundaries and additional context. Use a small LLM for synthesis with source access. Preserve provenance across reductions. Test against a direct long-context LLM on the same documents, using human-checked factuality, omissions, citations, numeric fidelity, time to complete and cost. A semantic score cannot provide Sudoku-style exact verification.
4. Test a local queue before Kubernetes. Scale only when batching, memory and concurrency measurements justify it. For production add authentication, rate limits, request deadlines, quotas, bounded queues, cancellation, private logs and input isolation. Treat document instructions as untrusted data. Keep software testing deferred until suitable training data and an isolated test environment exist.

Related research pointers for a future prior-art review include [the NCM paper](https://arxiv.org/abs/2610.14162), NCM-MLX, NCM-Apex, NCM-Benchmarks and PlanSpec for translation. Speed Is Confidence studies a TRM. Keep those results separate. Test-time augmentation, parallel sampling and stopping are established ideas. The specific allocation strategy needs controlled ablations before any novelty claim.
