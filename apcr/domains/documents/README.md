# Long-document QA domain

Synthetic, seeded long documents with planted questions (`generator.py`), BM25 and two-hop retrieval
(`retrieval.py`, recall in `retrieval_recall.json` from `measure.py`), the `DocumentDomain` (`__init__.py`) and an
offline verifier measurement (`verifier_eval.py`). Everything is standard library and runs without a model.

## Difficulty rubric

Each question gets a stratum, stored as `task.meta["stratum"]`. The runner logs it in `raw.jsonl`. `task.public()`
leaves it out, because it would tell a strategy that a question is unanswerable.

| Stratum | Question types | What supports the gold answer |
|---|---|---|
| `single-hop` | `single_hop`, `temporal` | one sentence that names the asked entity. `temporal` also has an older, superseded value elsewhere. |
| `two-hop` | `multi_hop` | a rule that names a division (it shares words with the question) plus a sentence naming that division's head (it shares none). The division is the bridge entity. The two sentences are at least (sections - 1) // 2 sections apart. |
| `multi-evidence` | `contradiction`, `aggregation` | two to four independent sentences about the same entity, compared or summed. There is no bridge entity. |
| `unanswerable` | `unanswerable` | nothing: the asked entity variant or approval item never appears, so the gold is `NOT IN DOCUMENT` (abstention is correct). |

Every type also plants distractors: near-duplicate entities, a deputy head, a decoy approval chain and a decoy plant.

Knobs, set per entry of `tasks.documents` in a config:

- `words`: the document length (about ±10 %).
- `n_docs`: splits the text into several documents.
- `distractors` (default 1): the distractor density. A value of d > 1 adds d - 1 more near-duplicates:
  - depot variants with other compass directions (`single_hop`: up to 3 more; `unanswerable` depot form: up to 2 more);
  - "was head of the division until <year before 2015>" sentences (`multi_hop`);
  - decoy-plant quarterly counts (`aggregation`: up to 4 in all).

  `temporal` and `contradiction` do not change.

With `distractors` = 1 the ids, texts and questions are the same as before the knob existed. Other values add a
`-<d>x` suffix to the document id and the `level`. `tasks.strata` (a list of stratum names) keeps only those strata.
Generation is seeded and deterministic.

## Verification (ground-truth-free)

`DocumentDomain(verification="provenance")` is the default. A candidate is verified only if its JSON line quotes its
evidence and all of these hold:

1. **Verbatim.** Every evidence entry has an id that is shown in the prompt (the provided passages). Its quote has at
   least 3 words and occurs verbatim in that sentence after whitespace normalisation. The match is case-sensitive.
2. **Answer contained.**
   - A non-numeric answer must be a normalized substring of one quote.
   - Every number of a numeric answer must occur in some quote.
   - Alternatively, a single-number answer may equal a sum that takes one number from each quote (aggregation).
3. **Anchored.**
   - Take the question's top BM25 sentence and the question terms it contains. A sentence that contains all of
     those terms is anchored.
   - At least one quote must come from an anchored sentence.
   - Every other quote must share a bridge term with an anchored quote. A bridge term is a capitalized word that does
     not start the quote, or a number of two or more digits.

   On a two-hop question the head's sentence shares no words with the question. It is therefore accepted only
   together with a quote from the rule, and the two quotes must name the same division. So each hop needs its own
   quote, and the bridge entity must appear in both.

The rule reads only `task.prompt` and `task.public_data`, never gold or the hidden stratum. A test fails if
`verify` touches `gold`.

In this mode every prompt asks for the quoted JSON line, and `extract` always parses it. This is needed because
Direct, refinement and sampling call the domain with `structured=False`.

`verification="legacy"` keeps the earlier rule: cited ids exist, optional quotes are normalized substrings, and the
answer is supported by the cited sentences. Legacy prompts are unchanged. `abstention_verified` works in both modes:
an explicit abstention gives `None` (not checkable) unless that option is `True`.

**Known limits.** String rules cannot tell these apart:

- "deputy head" from "head";
- the superseded value from the current one;
- a near-duplicate entity ("X East depot") from the asked one, when both match the question equally well.

Such candidates can be verified while wrong. `verifier_eval.py` counts them.

## Measuring the verifier

```
python -m apcr.domains.documents.verifier_eval runs/apcr/<run>/<arm>/raw.jsonl
python -m apcr.domains.documents.verifier_eval runs/apcr/<run>/*/raw.jsonl --config configs/apcr/<config>.json --verification provenance
```

The tool reports these per stratum and for `all`:

- coverage;
- precision of verified answers;
- false accepts and the false-acceptance rate;
- abstention rate and correct abstentions (on `unanswerable`, the abstention rate is the abstention correctness);
- the final-answer abstention rate.

With `--config`, the tasks are rebuilt and every stored candidate is re-verified from its logged answer and JSON note.
This is needed for arms that do not verify, because they log `verified = None`.
