# APCR stage 3: preregistered confirmatory protocol (math)

Status: **DRAFT**. Values marked `[DEV]` are set from the exploratory development run `math-dev-3-qwen8b` before the freeze. Nothing in this protocol may change after the freeze tag `apcr-stage3-freeze-v1`. Deviations are logged as dated notes and never applied silently.

## 1. Purpose and the standard of comparison

The question is whether adaptive escalation with ground-truth-free verification gives more correct answers per unit of computation than the strongest fixed strategy available with the same model.

APCR is not optimised to beat majority voting. Every comparison is made against the **strongest-baseline frontier**:
- **What it contains:** the upper concave envelope of the accuracy-against-mean-token points of every fixed baseline configuration measured in the run, plus the free "answer nothing" point (0, 0):
  - direct (temperature 0);
  - sequential refinement after r = 0..R rounds;
  - self-consistency with k = 1..K samples.
- **Why the envelope:** randomising per task between two configurations achieves any intermediate mean cost at the interpolated accuracy.
- **Beyond the most expensive point:** the frontier is held flat.
- **The comparison:** an arm is compared with the frontier at its own mean token cost.
- **Cost:** the measure is prompt plus completion tokens of every call, as counted by the backend. Wall time and backend compute time are reported but are not the matching variable.

Sequential refinement is a primary baseline. In the pilots it matched 8-sample majority voting at 38% of the tokens.

## 2. Model, decoding and environment

- **Model:** `qwen-local`, Qwen3 8B, Q4_K_M, through Ollama, thinking off, num_ctx 4096. Model digest recorded at freeze.
- **Generation limit:** `[DEV]` tokens per call (Q-B).
- **Temperatures:** greedy (0) for direct, refinement and escalation stages 1–2; 0.7 for sampling.
- **Seeds:** task seed = seed_base + task index. Sample i uses seed task_seed·1000 + i.
- **Concurrency:** 1. Pilot 1 measured no throughput gain from concurrent requests on this setup.
- **Machine:** RTX 3060 Ti 8 GB. No other model workload may run during the evaluation.

## 3. Data (frozen before any model output on them)

- **Benchmark pool:** `confirm_pool.jsonl`, sha256 168004c9dd8c...
  - GSM8K-Platinum test, strata by the number of reference calculation steps: gsm-2 (2 or fewer), gsm-3, gsm-4, gsm-5+.
  - MATH test, numeric-answer subset, strata by level: math-L1 to math-L5.
  - The dev split (10 per stratum) is disjoint.
- **Confirmatory sample:** `[DEV: n per stratum from the power analysis]` problems per stratum, drawn with seed 20261218 from the pool. The sampled id list and its hash are frozen.
- **Contamination-free control:** `[DEV: n]` freshly generated problems (`apcr.domains.math.generator`, seed 20261219, levels 1–4). It is reported separately, because GSM8K and MATH test items are public and their contamination of the model's training data is **unresolved**.
- **Exclusions:** none after the freeze. A task with an unparseable gold (not expected; checked at freeze) is reported and dropped from every arm.

## 4. Arms (all run on every task, in a fixed order per task)

| Label | Strategy | Settings |
|---|---|---|
| direct | Direct | temperature 0 |
| refineR | SequentialRefine | rounds R = `[DEV]`, temperature 0, stops when an answer is unchanged by a review |
| scK | IndependentSampling | K = `[DEV]` samples, temperature 0.7, plurality vote |
| pool | IndependentSampling, structured, verification recorded but not used | n = `[DEV]`; sample i has the same seed as escalation's parallel sample i |
| escalate | Escalate | refine_rounds, parallel_max, step, parallel_agree, fallback = `[DEV]` |

**Verifier:** v2 provenance, policy `[DEV]` (strict = max_asserted 0, or a looser policy if the dev run shows it is equally precise), repair `[DEV]` (on or off).

## 5. Hypotheses and confirmatory criteria

Bootstrap: paired over tasks, 10,000 resamples, seed 20261218. Holm correction across H1 and H2 at family-wise alpha 0.05, using one-sided bootstrap p-values. H3 is judged by its Wilson bound alone.

| | Question | Statistic | Criterion |
|---|---|---|---|
| **H1** (primary) | Does escalation beat the strongest baseline at equal compute? | Δ1 = acc(escalate) − frontier(mean tokens of escalate), benchmark sample | Supported if Holm p < 0.05 and the 95% CI of Δ1 lies above 0. Not supported otherwise, including when the CI contains 0. Δ1 and its CI are reported either way. |
| **H2** (Q-C) | Is a verified decision more often correct than an unverified one? | Precision of verified final decisions minus accuracy of non-verified final decisions (escalate arm) | Supported if Holm p < 0.05 and the CI lies above 0 |
| **H3** (Q-A) | Is the v2 verifier precise? | Candidate-level precision of v2 verification in the pool arm | Supported if the Wilson 95% lower bound is ≥ 0.95 |

These are descriptive and get no hypothesis test:
- **Q-A (comparative):** v2 against v1 coverage, precision and false acceptance on the dev problems (exploratory; v1 was measured there only).
- **Q-B:** the frontier at the chosen limit against the frontier simulated at 900 tokens, for direct and SC. A completion longer than 900 tokens counts as unanswered at 900 tokens.
- **Q-C:** risk-coverage of verified decisions, and replayed early-stop controllers against the frontier.

Every arm, stratum and descriptive quantity is reported, whatever it shows:
- accuracy with Wilson CIs;
- abstentions;
- incorrect accepts;
- mean tokens, calls, backend seconds, and wall time at p50, p95 and p99;
- escalation stop reasons, with accuracy for each.

## 6. Power

`[DEV: computed from the dev run's paired discordance between escalate and the frontier-matching baseline mixture; the target is 80% power for a 3-point Δ1 at one-sided alpha 0.025 (Holm's smallest threshold for two tests), with the confirmatory n capped by the compute budget in section 7. If the cap binds, the detectable effect at 80% power is stated instead.]`

## 7. Compute budget

`[DEV: mean tokens per task per arm on the dev run × n, at a measured ~71 output tokens/s.]` The run is checkpointed (resumable per task and arm). Interruptions are logged and do not change the analysis.

## 8. Analysis code and freeze

- Analysis: `apcr/stage3_analysis.py` at the frozen commit. No change after the freeze; a bug is handled as a logged deviation through a wrapper, as in Sudoku Phase 3 N-2.
- Freeze contents: this protocol, the config, the sampled task file and its hash, the code commit, the model digest, and a `prereg_check` script that re-verifies all hashes before the run starts.
- Before the freeze the protocol gets an independent review in the research-system pipeline (GPT reviewer, Claude-family excluded).

## 9. Reporting rules

- No threshold, arm, stratum or metric is added, dropped or changed after the freeze.
- Negative and null results are reported in full.
- Exploratory analyses are labelled as exploratory.
- The confirmatory run and its exploratory follow-ups are reported in separate sections.
