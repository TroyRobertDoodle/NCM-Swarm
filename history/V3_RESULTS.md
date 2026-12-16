# NCM adaptive accuracy optimization

All results are actual pretrained-model CPU experiments, except explicitly labeled composed-time replays. Two fresh disjoint neural test sets of 160 each, plus one further disjoint live hybrid set of 128. No NCM retraining.

## Development selection (22 prior single-candidate failures)

| Scheme | Recovered within 4 retries | Recovered within 8 retries | Mean CPU ms |
|---|---:|---:|---:|
| symmetry | 16/22 | 17/22 | 644.1 |
| varied_soft | 15/22 | 16/22 | 667.2 |
| soft_hard | 13/22 | 16/22 | 706.8 |

Frozen selection: symmetry.

## Pure neural adaptive search, pooled 320 boards

| Total cap | Primary solved (160) | Confirmation solved (160) | Pooled solved | Accuracy | Mean CPU ms | P95 ms | Maximum ms | Average candidates |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 145 | 143 | 288/320 | 90.000% | 198.1 | 244.0 | 370.1 | 1.000 |
| 5 | 154 | 153 | 307/320 | 95.938% | 246.6 | 661.8 | 965.3 | 1.400 |
| 9 | 157 | 155 | 312/320 | 97.500% | 266.3 | 703.0 | 1536.5 | 1.562 |
| 17 | 158 | 156 | 314/320 | 98.125% | 288.1 | 703.0 | 2647.3 | 1.762 |
| 33 | 159 | 157 | 316/320 | 98.750% | 319.3 | 703.0 | 4568.6 | 2.062 |
| 65 | 159 | 157 | 316/320 | 98.750% | 362.6 | 703.0 | 8053.2 | 2.462 |
| 97 | 159 | 157 | 316/320 | 98.750% | 405.7 | 703.0 | 11497.7 | 2.862 |
| 129 | 159 | 158 | 317/320 | 99.062% | 448.9 | 703.0 | 15114.8 | 3.263 |
| 161 | 159 | 158 | 317/320 | 99.062% | 481.5 | 703.0 | 17972.3 | 3.562 |
| 193 | 159 | 158 | 317/320 | 99.062% | 516.4 | 703.0 | 21840.5 | 3.862 |
| 225 | 159 | 158 | 317/320 | 99.062% | 550.1 | 703.0 | 25614.2 | 4.162 |
| 257 | 159 | 158 | 317/320 | 99.062% | 582.5 | 703.0 | 29423.8 | 4.463 |

Up to cap 65, actual sequential adaptive stages were executed with exact stopping. The extension was measured in a separate warmed run; for caps above 65 the latency is a sum of those measured stage times and does not include cross-run model loading. No LLM or GPU timings.

## Bounded symbolic diagnostics (distinct from pure NCM)

On the 32 original failures, the 64-assignment NCM probability-guided search recovered 16; the identical-budget ascending-digit search recovered 11.

| Standalone bounded classical solver | Solved | Accuracy | Mean CPU ms |
|---|---:|---:|---:|
| 64 assignments | 182/320 | 56.88% | 0.429 |
| 256 assignments | 314/320 | 98.12% | 0.639 |

The symbolic solver is a competitive baseline on Sudoku. Hybrid improvements cannot be solely attributed to NCMs.

## Independent actual hybrid validation

The hybrid was selected after studying pooled results, then frozen before testing on 128 further boards excluded from all earlier runs. It uses a single NCM, then a model-guided repair and an unguided repair (64 assignments per mode) if needed, followed by the symmetry retry policy up to cap 129. Full contiguous latency measured, including repairs. Unlike the previous repair replay, this is an actual execution of the assembled pipeline.

- Single model solved 110/128 of the live hybrid set before escalation.
- Hybrid solved 127/128 (99.219%; Wilson 95% interval 95.71–99.86%).
- Mean latency 476.2 ms, median 204.4 ms, P95 702.0 ms, max 13556.5 ms.
- Average NCM candidates 3.469; method counts {'single': 110, 'neural_retry': 10, 'guided_repair': 7, 'abstain': 1}.

This hybrid uses task-specific classical constraint search, so do not describe its accuracy as pure neural-model reasoning. Ordinary Sudoku is a methodological testbed; transfer to other problems requires separate evaluation.

## Verification

Structural recheck of 1428 neural candidates across the two pure-neural runs and extension, 352 accepted candidates, zero accepted reference mismatches, and 16/16 exact unmodified-generator parity checks. All accepted outputs in the independent live hybrid run are also verified and matched against dataset reference solutions. See recorded JSONL and verification files.

## Interpretation

- The pure neural accuracy ceiling observed is 317/320 (99.0625%) at cap 129. Increasing to 257 solved no additional boards, while raising latency; choose smaller caps when tail latency matters.
- The cap-33 policy solved 316/320 (98.75%) with 2.06 candidates per board on average. It explored many candidates only when verification rejected the first solution. Cap 9 offers a smaller latency increase with 97.5% accuracy.
- A stronger test-time diversification strategy and dynamic retry budget helped. Learned intermediate pruning was intentionally disabled; these results do not establish improvement from ranking or latent branching.
- The full dataset is still not a fresh external distribution. No conclusion about general LLM reasoning superiority, GPU latency, or software testing follows from these results.

The live hybrid was independently rechecked after completion. Its first-stage single-candidate baseline averaged 209.0 ms. The actual pipeline averaged 476.2 ms, with a long tail caused by rare expensive retries. The preceding composed repair replay is not a reliable predictor of end-to-end latency on a different sample. The hybrid correctly solved 127 of 128 fresh boards; it did not attain 100% in the live test.
