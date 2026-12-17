# Phase 3 notes and deviations log

Entries are appended after the freeze tag `phase3-freeze-v1`. None of them changes a frozen file, threshold, arm, seed or analysis step. An entry can only add disclosure or add an analysis that is labelled exploratory.

## N-1 (2026-12-16, local time EST): NCM Studio boards overlap Set B

**Finding.** NCM Studio (a separate local project in `Downloads\NCM-Studio`, not part of this repository) ran a 96-board CPU comparison of its own scheduling policies. Its `protocol.json` (seed 34109) draws those boards from the vendor test set while excluding the 640 boards of `history/splits.json`. All 96 are therefore members of Set B (1,360 unused vendor boards). None is in Set A (fresh), and none is among the 640 previously used boards. The 96 vendor indices, extracted from Studio's `protocol.json` on 2026-12-16 (EST), are in `phase3/notes/studio_overlap_vendor_ids.json`.

**What it means.**
- Set B was described as "never used in any earlier split". That is true for the NCM Lab splits, but 96 of its 1,360 boards (7.1 %) had been scored before, by Studio, with the same checkpoint.
- No tuning followed from those scores, as far as the evidence shows. NCM Lab's cap set and schedules are documented as derived from the `history/` studies on the 640 Set P boards (`history/V3_RESULTS.md`); Studio reuses a subset of the same caps (1/5/9/17/33) rather than introducing new ones. File dates cannot settle the order (Lab's public commit is dated 2026-12-16, Studio's files 2026-12-15, but both were imported from earlier work), so this rests on the documented derivation, not on timestamps. The Phase 3 protocol, its thresholds and its arms were written without reading Studio's results, and the frozen arms use the Lab policy unchanged.
- So the exposure is "previously scored, not tuned on". It does not bias the policies being evaluated, and Set A, the confirmatory set, is unaffected.

**Action.** No frozen element changes. When Set B results exist, the report will add one **exploratory, post-hoc** sensitivity analysis: every Set B metric recomputed with the 96 Studio boards excluded (n = 1,264). It will be labelled as such and reported next to the frozen Set B numbers, whatever it shows. The Set B label becomes "unused by NCM Lab; 96 boards previously scored by NCM Studio".
