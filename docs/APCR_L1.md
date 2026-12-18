# APCR-L1: what the literature review established, and what it left open

APCR-L1 is a literature item in the private research pipeline (research-system, item 10). It was reviewed in eleven rounds by an independent GPT reviewer and accepted in review 44 on 2026-12-16. Its verification script was then re-run successfully on a separate worker. "Accepted" means the bounded literature synthesis below is supported at its stated evidence level. It is not peer review, and it says nothing about how APCR performs.

## Accepted conclusions

1. **Every APCR component has at least partial published precedent.** The review found clear precedent for adaptive computation allocation, parallel reasoning workers and iterative verification. Model coordination has partial precedent ("yes, partly"), and so does structured information exchange ("partly"). Two forms are not clearly established in the sources found: typed, verifier-gated exchange between workers, and per-step verified coordination.
2. **The bounded search found no source that integrates all five components with a rigorous equal-compute comparison.** The search was non-exhaustive, so this is absence of evidence, not proof of absence. Individual systems cover subsets of the components: Anytime Verified Agents, DAAO and ThreadWeaver.
3. **Reported evidence about multi-agent gains is heterogeneous.** Studies differ in protocol, task and how they define a budget, and no direction of the evidence can be concluded. Two examples:
   - Choi et al. (2025) state that majority voting alone accounts for most of the gains attributed to multi-agent debate.
   - Wunderlich et al. (2026) report small gains for debate and mixture-of-agents over self-consistency under theoretical compute accounting. Their per-estimate intervals do not settle whether those differences are significant, and their self-consistency baseline may not use majority voting.
4. **The name "APCR" sits next to an established research line**, "Adaptive Parallel Reasoning" (APR, ThreadWeaver, Multiverse, Parallel-R1). The name stays a working designation pending terminology review.

Evidence level: most sources were read at abstract level, some only at search-snippet level. One review agent did the search under a directional instruction (to look for evidence that multi-agent gains vanish at equal compute), which is a disclosed risk of selection bias.

## Unresolved research questions (what the experiments must answer)

- **Q1.** With measured, matched budgets, does coordinated inference beat independent sampling with majority voting? The literature examples do not establish this for that exact comparison.
- **Q2.** Does it beat single-agent inference (direct, and sequential self-refinement) at the same measured cost?
- **Q3.** Does adaptive allocation beat fixed-width sampling at equal cost?
- **Q4.** Does ground-truth-free verification reduce incorrect accepts, and at what cost in abstentions?
- **Q5.** Does any of this hold for a small local model on an 8 GB GPU? APCR-L1 established no hardware-specific gap, so this is open by default.
- **Q6.** Does structured, minority-preserving exchange add anything beyond voting? Choi et al. suggest voting explains most of debate's gain.

## How the framework addresses them (design, not results)

- `apcr/strategies.py` provides the mandatory single-agent and majority-vote baselines.
- `apcr/coordination_analysis.py` matches every arm to the self-consistency cost curve by mean measured tokens. A curve point within 10 % is used, otherwise the curve is interpolated between bracketing points, otherwise the arm is reported as unmatched. A paired bootstrap includes the interpolation uncertainty.
- Calls and compute time are reported alongside, but they are not matched.

These rules are exploratory until a preregistration fixes them for a confirmatory run. No model-backed result exists yet.
