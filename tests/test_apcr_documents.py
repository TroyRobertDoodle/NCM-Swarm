"""Offline tests for the APCR long-document domain (no model, no network): generator, retrieval, domain, runner.
Run: python -m unittest tests.test_apcr_documents"""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from apcr import run as runner
from apcr.domain import Task
from apcr.domains.documents import ABSTAIN, QUOTE, STRUCT, DocumentDomain, load_tasks, numbers, supported
from apcr.domains.documents import verifier_eval
from apcr.domains.documents.generator import STRATUM, generate, generate_document
from apcr.domains.documents.measure import measure
from apcr.domains.documents.retrieval import (BM25, build_context, chunks, context_tokens, estimate_tokens, iterative_context, render,
                                              salient_terms, segment, topk_context)
from apcr.models import ScriptedModel
from apcr.strategies import APCR, Direct, IndependentSampling

TYPES = {"single_hop", "multi_hop", "temporal", "contradiction", "aggregation", "unanswerable"}
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "apcr" / "documents-pilot-qwen8b.json"
DEV_CONFIG = CONFIG.with_name("documents-dev-qwen8b.json")


def reply(answer, ids=(), quotes=None):
    s = f"Reasoning...\nFinal answer: {answer}\nEvidence: {', '.join(ids) or 'none'}"
    if quotes is not None:
        s += "\n" + json.dumps(dict(answer=str(answer), evidence=[dict(id=i, quote=q) for i, q in zip(ids, quotes)]))
    return s


class Generator(unittest.TestCase):
    def test_deterministic_and_seeded(self):
        a, b = generate_document(3, 2000), generate_document(3, 2000)
        self.assertEqual(a["texts"], b["texts"])
        self.assertEqual(a["questions"], b["questions"])
        self.assertNotEqual(generate_document(4, 2000)["texts"], a["texts"])

    def test_lengths_and_question_types(self):
        for words in (2000, 8000, 32000, 64000):
            d = generate_document(1, words, per_type=2)
            self.assertLess(abs(d["words"] - words) / words, 0.1, words)
            self.assertEqual([q["type"] for q in d["questions"]].count("temporal"), 2)
            self.assertEqual({q["type"] for q in d["questions"]}, TYPES)
            self.assertEqual(len({s.id for s in d["sentences"]}), len(d["sentences"]))

    def test_gold_answers_are_in_gold_evidence(self):
        for seed in range(15):
            d = generate_document(seed, 2000, n_docs=1 + seed % 3, per_type=2)
            table = {s.id: s.text for s in d["sentences"]}
            n = d["n_sections"]
            for q in d["questions"]:
                ev = [table[i] for i in q["evidence"]]
                t, ans = q["type"], q["answer"]
                if t == "unanswerable":
                    self.assertEqual((ans, ev), (ABSTAIN, []))
                elif t == "aggregation":
                    self.assertEqual(sum(numbers(e)[0] for e in ev), int(ans))
                    self.assertEqual(len(ev), len(set(ev)))
                else:
                    for v in ([ans] if not ans.startswith("CONFLICT") else ans[9:].split(" vs ")):
                        self.assertTrue(any(v in e for e in ev), (q, ev))
                    self.assertTrue(supported(ans, ev)[0], q)
                if t == "multi_hop":  # distant dependency: fact and rule at least half the sections apart
                    self.assertEqual(len(ev), 2)
                    self.assertGreaterEqual(q["span_sections"], (n - 1) // 2)
                    self.assertIn(ans, ev[0])
                    self.assertNotIn(ans, ev[1])
                if t == "temporal":
                    old = q["superseded"]
                    self.assertNotEqual(old, ans)
                    self.assertTrue(any(f" {old} credits" in s for s in table.values()))

    def test_near_duplicate_distractors_present(self):
        d = generate_document(5, 2000)
        text = "\n".join(d["texts"])
        q = next(q for q in d["questions"] if q["type"] == "single_hop")
        name = q["question"].split("of the ")[1].split(" depot")[0]
        self.assertEqual(sum(f"The {name} " in s.text and "depot" in s.text for s in d["sentences"]), 2)  # gold + variant
        self.assertIn("deputy head", text)

    def test_multi_document_variant(self):
        d = generate_document(2, 3000, n_docs=3)
        self.assertEqual(len(d["texts"]), 3)
        self.assertTrue(all(s.id.startswith(("D1.", "D2.", "D3.")) for s in d["sentences"]))
        q = next(q for q in d["questions"] if q["type"] == "multi_hop")
        self.assertNotEqual(q["evidence"][0].split(".")[0], q["evidence"][1].split(".")[0])  # crosses documents
        self.assertEqual(len(generate(1, [dict(words=1500, count=2), dict(words=1500, n_docs=2)])), 3)


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.doc = generate_document(7, 8000)
        self.sents = self.doc["sentences"]

    def test_segment_stable_ids(self):
        text = "# Doc\n## Intro\nFirst one. Second one.\nThird one.\n## Next\nAlpha 2024-01-02 here."
        s = segment(text, "D1.")
        self.assertEqual([x.id for x in s], ["D1.S1.1", "D1.S1.2", "D1.S1.3", "D1.S2.1"])
        self.assertEqual(s[3].text, "Alpha 2024-01-02 here.")
        self.assertEqual(segment(text, "D1."), s)
        self.assertEqual([x.id for x in segment("No heading. Two.")], ["S1.1", "S1.2"])

    def test_token_estimate(self):
        self.assertEqual(estimate_tokens("one two three"), 4)  # 3 words * 4/3 = 4 > 13 chars / 4
        self.assertEqual(estimate_tokens("x" * 40), 10)
        self.assertGreaterEqual(context_tokens(self.sents), estimate_tokens(render(self.sents)))

    def test_bm25_finds_planted_fact(self):
        idx = BM25([s.text for s in self.sents])
        for q in self.doc["questions"]:
            if q["type"] in ("single_hop", "temporal"):
                top = [self.sents[i].id for i in idx.top(q["question"], 5)]
                self.assertIn(q["evidence"][0], top, q)

    def test_context_builders(self):
        q = next(q for q in self.doc["questions"] if q["type"] == "single_hop")
        with self.assertRaises(ValueError):
            build_context(self.sents, q["question"], 3000, "full")
        ctx, mode = build_context(self.sents, q["question"], 3000, "auto")
        self.assertEqual(mode, "bm25")
        self.assertLessEqual(estimate_tokens(ctx), 3000)
        self.assertIn(f"[{q['evidence'][0]}]", ctx)
        small = topk_context(self.sents, q["question"], 10_000, k=3)
        self.assertEqual(small.count("\n["), 3 - small.startswith("["))
        short = generate_document(7, 1500)["sentences"]
        self.assertEqual(build_context(short, "x", 10_000)[1], "full")

    def test_topk_matches_reference_fill(self):  # the incremental budget count equals the old re-render-every-step loop
        for q in self.doc["questions"]:
            for budget in (200, 1500):
                idx, chosen = BM25([s.text for s in self.sents]), []
                for i in idx.top(q["question"], len(self.sents)):
                    if context_tokens([self.sents[j] for j in sorted(chosen + [i])]) > budget:
                        break
                    chosen = sorted(chosen + [i])
                self.assertEqual(topk_context(self.sents, q["question"], budget), render([self.sents[j] for j in chosen]))

    def test_salient_terms(self):
        terms = salient_terms(["Requests for vans must be approved by the head of the Kavel division in March 2021.",
                               "Kavel Dortas was appointed."], "Who approves requests for vans?")
        self.assertEqual(terms, ["Kavel", "March", "2021", "Dortas"])  # sentence-initial words and query words skipped

    def test_twohop_recovers_multi_hop_bridge(self):
        for seed in range(4):
            d = generate_document(seed, 8000, n_docs=1 + seed % 2)
            sents = d["sentences"]
            q = next(q for q in d["questions"] if q["type"] == "multi_hop")
            fact, rule = q["evidence"]
            for k in (None, 3):
                bm = topk_context(sents, q["question"], 1500, k)
                self.assertIn(f"[{rule}]", bm)
                self.assertNotIn(f"[{fact}]", bm)  # the defect: the bridging fact shares no words with the question
                two = iterative_context(sents, q["question"], 1500, k)
                self.assertIn(f"[{fact}]", two, (seed, k))
                self.assertIn(f"[{rule}]", two)
                self.assertLessEqual(estimate_tokens(two), 1500)
            self.assertEqual(build_context(sents, q["question"], 1500, "auto-twohop"), (iterative_context(sents, q["question"], 1500), "twohop"))
            self.assertEqual(build_context(sents, q["question"], 10**6, "auto-twohop")[1], "full")
            with self.assertRaises(ValueError):
                build_context(sents, q["question"], 1500, "nope")

    def test_iterative_hook(self):
        q = next(q for q in self.doc["questions"] if q["type"] == "multi_hop")
        fact = q["evidence"][0]
        division = next(s.text for s in self.sents if s.id == fact).split("head of the ")[1].split(" division")[0]
        calls = []

        def model_follow_up(question, texts):  # stands in for a model writing the next query
            calls.append(texts)
            return f"appointed head {division}"
        self.assertIn(f"[{fact}]", iterative_context(self.sents, q["question"], 1500, follow_up=model_follow_up))
        self.assertEqual(len(calls), 1)
        hop1 = iterative_context(self.sents, q["question"], 1500, follow_up=lambda *a: None)
        self.assertEqual(hop1, topk_context(self.sents, q["question"], 1500))  # no follow-up: plain top-k
        self.assertEqual(iterative_context(self.sents, q["question"], 1500, hops=1), hop1)

    def test_recall_measurement_offline(self):
        r = measure(seeds=(9101,), budgets=(1500,))["budgets"]["1500"]["methods"]
        self.assertEqual(r["bm25"]["multi_hop"]["complete"], 0.0)
        self.assertEqual(r["twohop"]["multi_hop"]["complete"], 1.0)
        self.assertNotIn("unanswerable", r["bm25"])
        self.assertNotIn("full", r)  # no pilot document fits 1500 tokens

    def test_chunks_cover_in_order_within_budget(self):
        cs = chunks(self.sents, 1500)
        self.assertGreater(len(cs), 5)
        self.assertEqual([s for c in cs for s in c], self.sents)
        self.assertTrue(all(estimate_tokens(render(c)) <= 1500 for c in cs))


class DomainTests(unittest.TestCase):
    def setUp(self):
        self.d = DocumentDomain()
        self.tasks = load_tasks(dict(source="documents", seed=1, documents=[dict(words=2000)], token_budget=6000))
        self.by = {t.gold["type"]: t for t in self.tasks}
        self.table = self.tasks[0].public_data["sentences"]

    def gold_reply(self, task, structured=True):
        g = task.gold
        return reply(g["answer"], g["evidence"], [self.table[i] for i in g["evidence"]] if structured else None)

    def test_tasks_hide_gold(self):
        self.assertEqual({t.gold["type"] for t in self.tasks}, TYPES)
        for t in self.tasks:
            pub = json.dumps(t.public().meta)
            self.assertNotIn(t.gold["type"], pub)
            self.assertFalse(hasattr(t.public(), "gold"))
            self.assertIn("Question:", t.prompt)
            self.assertEqual(t.meta["context"], "full")

    def test_extract(self):
        c = self.d.extract("blah\nFinal answer: **416**\nEvidence: [S3.7], S10.2", False)
        self.assertEqual(c.answer, dict(text="416", evidence=["S3.7", "S10.2"]))
        c = self.d.extract(reply("Ana Bel", ["d1.s2.3"], ["ana bel was appointed"]), True)
        self.assertEqual((c.answer["text"], c.answer["evidence"]), ("Ana Bel", ["D1.S2.3"]))
        self.assertEqual(self.d.extract("Final answer: The value is not stated in the document.\nEvidence: S1.1", False).answer,
                         dict(text=ABSTAIN, evidence=[]))
        self.assertIsNone(self.d.extract("I am not sure.", False).answer)

    def test_verify_accepts_gold_and_rejects_fabrication(self):
        for t in self.tasks:
            ok, why = self.d.verify(t.public(), self.d.extract(self.gold_reply(t), True))
            if t.gold["type"] == "unanswerable":  # a correct abstention is still not checkable
                self.assertIsNone(ok, why)
                self.assertTrue(DocumentDomain(abstention_verified=True).verify(t.public(), self.d.extract(self.gold_reply(t), True))[0])
            else:
                self.assertTrue(ok, (t.gold, why))
        t = self.by["single_hop"].public()
        gid, ans = self.by["single_hop"].gold["evidence"][0], self.by["single_hop"].gold["answer"]
        bad = [reply(ans, ["S999.1"]),                                        # id does not exist
               reply(ans, [gid], ["this sentence was never written"]),        # quote not in the sentence
               reply(str(int(ans) + 1), [gid], [self.table[gid]]),             # answer not supported by citation
               reply(ans, [])]                                                 # no citation
        for r in bad:
            self.assertFalse(self.d.verify(t, self.d.extract(r, True))[0], r)
        self.assertIsNone(self.d.verify(t, self.d.extract("nothing", True))[0])

    def test_aggregation_sum_supported(self):
        cited = ["In Q one the plant logged 12 incidents.", "Later it logged 30 incidents.", "Finally 5 more."]
        self.assertTrue(supported("47", cited)[0])
        self.assertFalse(supported("48", cited)[0])

    def test_score_and_detail(self):
        t = self.by["temporal"]
        a = self.d.extract(self.gold_reply(t), True).answer
        before, gold_before = dict(a), t.gold
        self.assertTrue(self.d.score(t, a))
        self.assertEqual(a, before)  # the answer (shared with the candidate list) is not mutated
        self.assertNotIn("score", gold_before)  # nor is the original gold dict; a new one is bound
        s = t.gold["score"]
        self.assertEqual((s["evidence_recall"], s["evidence_precision"], s["used_superseded"]), (1.0, 1.0, False))
        old = self.d.extract(reply(t.gold["superseded"] + " credits", t.gold["evidence"]), False).answer
        self.assertFalse(self.d.score(t, old))
        self.assertTrue(t.gold["score"]["used_superseded"])
        self.assertEqual(self.d.score_detail(t, a)["correct"], True)  # a stale 'score' entry does not affect scoring
        mh = self.by["multi_hop"]
        half = self.d.extract(reply(mh.gold["answer"].upper(), mh.gold["evidence"][:1] + ["S1.1"]), False).answer
        self.assertTrue(self.d.score(mh, half))  # normalized name match
        self.assertEqual(mh.gold["score"]["evidence_recall"], 0.5)
        self.assertFalse(self.d.score(mh, None))
        self.assertEqual(mh.gold["score"]["evidence_recall"], 0.0)  # recorded for strategy-level abstentions too

    def test_unanswerable_needs_explicit_abstention(self):
        u = self.by["unanswerable"]
        self.assertTrue(self.d.score(u, self.d.extract(reply(ABSTAIN), False).answer))
        self.assertFalse(self.d.score(u, None))
        self.assertFalse(self.d.score(u, dict(text="416", evidence=["S1.1"])))
        self.assertFalse(self.d.score(self.by["single_hop"], dict(text=ABSTAIN, evidence=[])))

    def test_contradiction_scoring(self):
        g = Task("c", "q", dict(type="contradiction", answer="CONFLICT: 24 vs 36", evidence=[], superseded=None))
        self.assertTrue(self.d.score(g, dict(text="Conflict: 36 vs 24", evidence=[])))
        self.assertFalse(self.d.score(g, dict(text="24", evidence=[])))
        agree = Task("c", "q", dict(type="contradiction", answer="24", evidence=[], superseded=None))
        self.assertTrue(self.d.score(agree, dict(text="24", evidence=[])))
        self.assertFalse(self.d.score(agree, dict(text="CONFLICT: 24 vs 24", evidence=[])))
        self.assertEqual(self.d.key(dict(text="CONFLICT: 36 vs 24")), self.d.key(dict(text="conflict: 24 vs 36")))

    def test_apcr_prefers_cited_minority(self):
        t = self.by["single_hop"]
        gold = self.gold_reply(t)
        wrong = reply(str(int(t.gold["answer"]) + 7), ["S1.1"], ["fabricated words in a quote"])
        m = ScriptedModel(lambda msgs, temp, seed: gold if seed % 1000 in (3, 5) else wrong)
        o = APCR(m, self.d, initial=2, step=2, max_workers=8).run(t.public())
        self.assertTrue(self.d.score(t, o.answer))
        self.assertEqual(o.stop_reason, "agreement")
        o = Direct(ScriptedModel(lambda *a: wrong), self.d).run(t.public())
        self.assertFalse(self.d.score(t, o.answer))

    def test_apcr_does_not_settle_on_wrong_abstention(self):
        t = self.by["single_hop"]
        gold = self.gold_reply(t)
        m = ScriptedModel(lambda msgs, temp, seed: gold if seed % 1000 in (3, 5) else reply(ABSTAIN))
        o = APCR(m, self.d, initial=2, step=2, max_workers=8).run(t.public())
        self.assertTrue(self.d.score(t, o.answer), o.decisions)  # the two round-0 abstentions did not end the search
        self.assertEqual(o.decisions[0]["support"], 0)
        old = DocumentDomain(abstention_verified=True)
        o = APCR(m, old, initial=2, step=2, max_workers=8).run(t.public())
        self.assertEqual((o.answer["text"], o.stop_reason, o.cost["calls"]), (ABSTAIN, "agreement", 2))  # the old failure mode

    def test_strategies_may_still_abstain(self):
        u = self.by["unanswerable"]
        m = ScriptedModel(lambda *a: reply(ABSTAIN))
        for strat in (Direct(m, self.d), IndependentSampling(m, self.d, n=3), APCR(m, self.d, max_workers=4, abstain="fallback")):
            o = strat.run(u.public())
            self.assertEqual(o.answer, dict(text=ABSTAIN, evidence=[]), strat.name)
            self.assertTrue(self.d.score(u, o.answer))
        o = APCR(m, self.d, max_workers=4).run(u.public())  # strict: nothing verified -> strategy-level abstention
        self.assertTrue(o.abstained)
        self.assertIsNone(o.answer)
        self.assertFalse(self.d.score(u, o.answer))  # the documented trade-off
        self.assertTrue(all(c["verified"] is None for c in o.candidates))

    def test_retrieve_hook_on_public_task(self):
        t = self.by["multi_hop"]
        fact, rule = t.gold["evidence"]
        ctx = self.d.retrieve(t.public(), t.prompt.rsplit("Question: ", 1)[1], 400)
        self.assertIn(f"[{fact}]", ctx)
        self.assertIn(f"[{rule}]", ctx)
        self.assertLessEqual(estimate_tokens(ctx), 400)
        seen = []
        self.d.retrieve(t.public(), "anything", 400, follow_up=lambda q, texts: seen.append(q) or "")
        self.assertEqual(seen, ["anything"])


class RunnerTests(unittest.TestCase):
    def test_config_fits_context_and_runs_end_to_end(self):
        cfg = json.loads(CONFIG.read_text("utf-8"))
        tasks = runner.load_tasks(cfg["tasks"])
        self.assertEqual(len(tasks), 6 * sum(d["count"] for d in cfg["tasks"]["documents"]))
        d = DocumentDomain()
        max_out = max(a["gen"]["max_tokens"] for a in cfg["arms"])
        for t in tasks:
            user = d.solve_messages(t.public(), True)
            est = sum(estimate_tokens(m["content"]) for m in user) + 400  # 400: exchange digest / chat template headroom
            self.assertLessEqual(est + max_out, cfg["model"]["num_ctx"], t.id)
        self.assertEqual({t.meta["context"] for t in tasks if t.meta["words"] > 6000}, {"twohop"})
        for t in tasks:
            if t.meta["context"] == "twohop":  # retrieval mode now keeps both multi-hop evidence sentences
                self.assertTrue(all(f"[{i}]" in t.prompt for i in t.gold["evidence"]), t.id)
        self.assertEqual({t.meta["context"] for t in tasks if t.meta["words"] < 3000}, {"full"})

        def oracle(msgs, temp, seed):  # match the whole prompt: question wording recurs across documents
            t = next(t for t in tasks if t.prompt in msgs[-1]["content"])
            tab = t.public_data["sentences"]
            return reply(t.gold["answer"], t.gold["evidence"], [tab[i] for i in t.gold["evidence"]])
        small = {**cfg, "arms": cfg["arms"][:4]}
        with tempfile.TemporaryDirectory() as out:
            r = runner.execute(small, model=ScriptedModel(oracle), out=out, limit=8)
            # the oracle cites gold ids; APCR (strict) cannot verify the unanswerable abstentions, so it abstains there
            n_un = sum(t.gold["type"] == "unanswerable" for t in tasks[:8])
            self.assertEqual({k: s["correct"] for k, s in r.items()}, dict(direct=8, refine2=8, sc5=8, apcr=8 - n_un), r)
            for arm in small["arms"]:
                rows = [json.loads(l) for l in (Path(out) / arm["label"] / "raw.jsonl").read_text().splitlines()]
                for row in rows:
                    self.assertIn("type", row["gold"])
                    self.assertEqual(row["gold"]["score"]["correct"], row["correct"])  # this arm's score, not a stale one
                    self.assertIn("evidence_recall", row["gold"]["score"])
                    self.assertNotIn("score", row["answer"] or {})
                    self.assertFalse(any("score" in (c["answer"] or {}) for c in row["candidates"]))


def two_hop_parts(task):
    """Sentence ids of a multi_hop task: gold fact and rule, the deputy sentence, the decoy rule and the decoy head."""
    tab = task.public_data["sentences"]
    fact, rule = task.gold["evidence"]
    div = tab[fact].split("head of the ")[1].split(" division")[0]
    deputy = next(i for i, t in tab.items() if f"deputy head of the {div} division" in t)
    decoy_rule = next(i for i, t in tab.items() if "must be approved" in t and i != rule)
    decoy_div = tab[decoy_rule].split("head of the ")[1].split(" division")[0]
    decoy_head = next(i for i, t in tab.items() if f"appointed head of the {decoy_div} division" in t)
    return tab, fact, rule, deputy, decoy_rule, decoy_head


class StrataAndDensity(unittest.TestCase):
    def test_default_output_pinned(self):  # the density knob must not change the default documents
        d = generate_document(3, 2000, n_docs=2, per_type=2)
        self.assertEqual(hashlib.sha256(json.dumps([d["texts"], d["questions"]]).encode()).hexdigest(),
                         "c2050c8ce4e0b62808646ea0b2443ba5005cc232bc417e20d0509d98f2cd06d3")
        self.assertEqual((d["distractors"], d["id"]), (1, "doc3-2000w-2d"))
        with self.assertRaises(ValueError):
            generate_document(3, 2000, distractors=0)

    def test_distractor_density_adds_near_duplicates_and_keeps_gold_valid(self):
        for dx in (2, 3, 5):
            for seed in range(5):
                d = generate_document(seed, 2000, n_docs=1 + seed % 2, per_type=2, distractors=dx)
                self.assertEqual(d, generate_document(seed, 2000, n_docs=1 + seed % 2, per_type=2, distractors=dx))
                self.assertTrue(d["id"].endswith(f"-{dx}x"))
                self.assertLess(abs(d["words"] - 2000) / 2000, 0.1)
                table = {s.id: s.text for s in d["sentences"]}
                for q in d["questions"]:
                    ev = [table[i] for i in q["evidence"]]
                    if q["type"] == "unanswerable":
                        self.assertEqual((q["answer"], ev), (ABSTAIN, []))
                        continue
                    self.assertTrue(supported(q["answer"], ev)[0], q)
                    if q["type"] == "single_hop":  # gold + min(dx, 4) direction variants
                        name = q["question"].split("of the ")[1].split(" depot")[0]
                        self.assertEqual(sum(f"The {name} " in t and "depot" in t for t in table.values()), 1 + min(dx, 4))
                    if q["type"] == "multi_hop":
                        div = ev[0].split("head of the ")[1].split(" division")[0]
                        self.assertEqual(sum(f"was head of the {div} division until" in t for t in table.values()), dx - 1)
                        self.assertIn(q["answer"], ev[0])

    def test_strata_in_meta_hidden_from_strategies_and_filterable(self):
        src = dict(source="documents", seed=1, documents=[dict(words=2000), dict(words=2000, distractors=2)], token_budget=6000)
        tasks = load_tasks(src)
        self.assertEqual(set(STRATUM.values()), {"single-hop", "two-hop", "multi-evidence", "unanswerable"})
        for t in tasks:
            self.assertEqual(t.meta["stratum"], STRATUM[t.gold["type"]])
            self.assertNotIn("stratum", t.public().meta)  # would reveal unanswerable questions to a strategy
            self.assertIn("stratum", t.meta)              # ... but stays in the logged meta
        self.assertEqual({t.meta["level"] for t in tasks}, {"2000w-1d", "2000w-1d-2x"})
        self.assertEqual({t.meta["distractors"] for t in tasks}, {1, 2})
        only = load_tasks({**src, "strata": ["two-hop", "unanswerable"]})
        self.assertEqual(sorted(t.gold["type"] for t in only), ["multi_hop"] * 2 + ["unanswerable"] * 2)
        self.assertEqual([t.id for t in only], [t.id for t in tasks if t.meta["stratum"] in ("two-hop", "unanswerable")])
        with self.assertRaises(ValueError):
            load_tasks({**src, "strata": ["three-hop"]})


class Provenance(unittest.TestCase):
    def setUp(self):
        self.d = DocumentDomain(verification="provenance")
        self.tasks = load_tasks(dict(source="documents", seed=1, documents=[dict(words=2000)], token_budget=6000))
        self.by = {t.gold["type"]: t for t in self.tasks}
        self.tab = self.tasks[0].public_data["sentences"]

    def check(self, task, answer, ids, quotes=None, domain=None):
        d = domain or self.d
        quotes = [self.tab[i] for i in ids] if quotes is None else quotes
        return d.verify(task.public(), d.extract(reply(answer, ids, quotes), False))

    def test_gold_verifies_in_every_stratum(self):  # seeds, lengths, multi-document, densities, retrieval contexts
        for seed in range(6):
            for spec in (dict(words=2000, n_docs=1 + seed % 3), dict(words=8000, distractors=1 + seed % 4)):
                for t in load_tasks(dict(source="documents", seed=seed, documents=[spec], per_type=2, token_budget=5500, context="auto-twohop")):
                    tab = t.public_data["sentences"]
                    r = reply(t.gold["answer"], t.gold["evidence"], [tab[i] for i in t.gold["evidence"]])
                    ok, why = self.d.verify(t.public(), self.d.extract(r, False))
                    self.assertIs(ok, None if t.gold["type"] == "unanswerable" else True, (t.id, t.meta["context"], why))

    def test_two_hop_needs_both_hops_and_shared_bridge(self):
        t = self.by["multi_hop"]
        tab, fact, rule, deputy, decoy_rule, decoy_head = two_hop_parts(t)
        ans = t.gold["answer"]
        self.assertTrue(self.check(t, ans, [fact, rule])[0])
        self.assertTrue(self.check(t, ans, [rule, fact])[0])
        self.assertFalse(self.check(t, ans, [fact])[0])  # the answer hop alone shares nothing with the question
        self.assertFalse(self.check(t, ans, [rule])[0])  # the rule alone does not contain the answer
        decoy_person = tab[decoy_head].split(" was appointed")[0]
        self.assertFalse(self.check(t, decoy_person, [rule, decoy_head])[0])        # different division: no bridge
        self.assertFalse(self.check(t, decoy_person, [decoy_rule, decoy_head])[0])  # decoy chain: not anchored
        short = [tab[fact].split(" was ")[0] + " was appointed", tab[rule].split(" must ")[0]]
        self.assertFalse(self.check(t, ans, [fact, rule], short)[0])  # the bridge must be in both quotes, not just the sentences
        deputy_person = tab[deputy].split(" serves")[0]
        self.assertTrue(self.check(t, deputy_person, [rule, deputy])[0])  # documented limit: 'deputy head' passes string rules
        self.assertFalse(self.d.score(t, dict(text=deputy_person, evidence=[deputy])))

    def test_quotes_verbatim_in_provided_passages_and_contain_answer(self):
        t = self.by["single_hop"]
        gid, ans = t.gold["evidence"][0], t.gold["answer"]
        s = self.tab[gid]
        self.assertTrue(self.check(t, ans, [gid], ["  " + s.replace(" ", "\n ", 2)])[0])  # whitespace is normalised
        for q in (s.lower(), s.replace("capacity", "capacities"), s.split(" of ")[0], f"of {ans}"):
            self.assertFalse(self.check(t, ans, [gid], [q])[0], q)  # case-sensitive; verbatim; contains the answer; >= 3 words
        self.assertFalse(self.check(t, ans, ["S999.1"], [s])[0])
        self.assertFalse(self.d.verify(t.public(), self.d.extract(reply(ans, [gid]), False))[0])  # ids without quotes
        no_quote = f"Final answer: {ans}\n" + json.dumps(dict(answer=ans, evidence=[dict(id=gid)]))
        self.assertEqual(self.d.verify(t.public(), self.d.extract(no_quote, False)), (False, "evidence entry without a quote"))
        hidden = Task(t.id, t.prompt.replace(f"[{gid}]", "[gone]"), None, {}, t.public_data).public()
        ok, why = self.d.verify(hidden, self.d.extract(reply(ans, [gid], [s]), False))
        self.assertFalse(ok)
        self.assertIn("not among the provided passages", why)

    def test_numeric_rules_and_documented_limits(self):
        agg = self.by["aggregation"]
        self.assertFalse(self.check(agg, agg.gold["answer"], agg.gold["evidence"][:-1])[0])  # a missing quarter breaks the sum
        tmp = self.by["temporal"]
        old = next(i for i, x in self.tab.items() if f" {tmp.gold['superseded']} credits" in x)
        self.assertTrue(self.check(tmp, tmp.gold["superseded"], [old])[0])  # documented limit: the superseded value passes
        self.assertFalse(self.d.score(tmp, dict(text=tmp.gold["superseded"], evidence=[old])))

    def test_verify_never_reads_gold(self):
        class Spy:  # a task whose gold explodes on access; verify must give the same result as on the public task
            def __init__(self, t):
                self.id, self.prompt, self.meta, self.public_data = t.id, t.prompt, {}, t.public_data

            @property
            def gold(self):
                raise AssertionError("verify read the gold answer")
        for mode in DocumentDomain.MODES:
            for abstention_verified in (False, True):
                d = DocumentDomain(abstention_verified, mode)
                for t in self.tasks:
                    ev = t.gold["evidence"]
                    for r in (reply(t.gold["answer"], ev, [self.tab[i] for i in ev]), reply("999", ev, [self.tab[i] for i in ev]),
                              reply(ABSTAIN), reply("x y", ev)):
                        c = d.extract(r, False)
                        self.assertEqual(d.verify(Spy(t), c), d.verify(t.public(), c), (mode, t.id))

    def test_legacy_mode_kept_behind_option(self):
        legacy = DocumentDomain(verification="legacy")
        t, mh = self.by["single_hop"], self.by["multi_hop"]
        gid, ans = t.gold["evidence"][0], t.gold["answer"]
        plain = reply(ans, [gid])  # evidence ids, no quotes
        self.assertTrue(legacy.verify(t.public(), legacy.extract(plain, False))[0])
        self.assertFalse(self.d.verify(t.public(), self.d.extract(plain, False))[0])
        fact_only = reply(mh.gold["answer"], mh.gold["evidence"][:1], [self.tab[mh.gold["evidence"][0]]])
        self.assertTrue(legacy.verify(mh.public(), legacy.extract(fact_only, True))[0])  # the old rule accepts one hop
        self.assertFalse(self.d.verify(mh.public(), self.d.extract(fact_only, True))[0])
        pub, prev = t.public(), self.d.extract(plain, False)
        self.assertNotIn(STRUCT, legacy.solve_messages(pub, False)[-1]["content"])  # legacy prompts as before
        self.assertIn(STRUCT, legacy.solve_messages(pub, True)[-1]["content"])
        self.assertNotIn(STRUCT, legacy.refine_messages(pub, prev)[-1]["content"])
        self.assertIn(STRUCT, legacy.exchange_messages(pub, "A")[-1]["content"])
        for msgs in (self.d.solve_messages(pub, False), self.d.refine_messages(pub, prev), self.d.exchange_messages(pub, "A")):
            self.assertIn(QUOTE, msgs[-1]["content"])  # provenance asks for quotes in every prompt
        quoted = reply(ans, [gid], [self.tab[gid]])
        self.assertTrue(self.d.extract(quoted, False).note["evidence"])  # ... and parses them even when structured=False
        self.assertEqual(legacy.extract(quoted, False).note, {})
        with self.assertRaises(ValueError):
            DocumentDomain(verification="nope")


class VerifierEval(unittest.TestCase):
    def test_hand_made_rows(self):
        def cand(text, verified):
            return dict(answer=None if text is None else dict(text=text, evidence=[]), verified=verified, note={}, text="")
        rows = [dict(id="a", meta=dict(stratum="single-hop"), gold=dict(type="single_hop", answer="416"), answer=dict(text="416", evidence=[]),
                     candidates=[cand("416", True), cand("417", True), cand("417", False), cand(None, None), cand(ABSTAIN, None)]),
                dict(id="b", meta={}, gold=dict(type="unanswerable", answer=ABSTAIN), answer=dict(text=ABSTAIN, evidence=[]),  # pre-strata row
                     candidates=[cand(ABSTAIN, None), cand(ABSTAIN, None), cand("12", True)]),
                dict(id="c", meta={}, gold=dict(type="multi_hop", answer="Ana Bel"), answer=None,
                     candidates=[cand("ana bel", True), cand("Bo Tor", None)])]
        r = verifier_eval.evaluate(rows)
        self.assertEqual(r["single-hop"], dict(rows=1, answers=3, coverage=0.6667, precision=0.5, false_accepts=1, false_acceptance=0.5,
                                               not_checked=0, abstentions=1, abstention_rate=0.25, correct_abstentions=0,
                                               final_abstention_rate=0.0))
        self.assertEqual(r["unanswerable"], dict(rows=1, answers=1, coverage=1.0, precision=0.0, false_accepts=1, false_acceptance=1.0,
                                                 not_checked=0, abstentions=2, abstention_rate=0.6667, correct_abstentions=2,
                                                 final_abstention_rate=1.0))
        self.assertEqual((r["two-hop"]["coverage"], r["two-hop"]["precision"], r["two-hop"]["false_acceptance"], r["two-hop"]["not_checked"]),
                         (0.5, 1.0, 0.0, 1))
        self.assertEqual((r["all"]["rows"], r["all"]["answers"], r["all"]["precision"], r["all"]["false_accepts"], r["all"]["false_acceptance"]),
                         (3, 6, 0.5, 2, 0.5))
        self.assertIsNone(verifier_eval.evaluate([{**rows[0], "candidates": [cand("417", False)]}])["single-hop"]["precision"])

    def test_scripted_run_then_reverify(self):
        cfg = json.loads(DEV_CONFIG.read_text("utf-8"))
        tasks = runner.load_tasks(cfg["tasks"])

        def script(msgs, temp, seed):
            t = next(t for t in tasks if t.prompt in msgs[-1]["content"])
            tab, ev, s = t.public_data["sentences"], t.gold["evidence"], t.meta["stratum"]
            if s == "multi-evidence":  # wrong, and the number is in no quote
                return reply("7777", ev, [tab[i] for i in ev])
            if s == "unanswerable":
                first = next(iter(tab))
                return reply(ABSTAIN) if seed % 2 == 0 else reply("4242", [first], [tab[first]])
            return reply(t.gold["answer"], ev, [tab[i] for i in ev])
        small = {**cfg, "arms": [a for a in cfg["arms"] if a["label"] in ("direct", "sc8")]}
        with tempfile.TemporaryDirectory() as out:
            runner.execute(small, model=ScriptedModel(script), out=out, limit=12)
            raws = [str(Path(out) / a / "raw.jsonl") for a in ("direct", "sc8")]
            rows = [json.loads(l) for p in raws for l in Path(p).read_text("utf-8").splitlines()]
            logged = verifier_eval.evaluate(rows)
            self.assertEqual(logged["all"]["coverage"], 0.0)  # these arms do not verify: every answer is unchecked
            self.assertEqual(logged["all"]["not_checked"], logged["all"]["answers"])
            r = verifier_eval.evaluate(rows, DocumentDomain(**cfg["domain_options"]), {t.id: t for t in tasks})
            for s in ("single-hop", "two-hop"):
                self.assertEqual((r[s]["coverage"], r[s]["precision"], r[s]["false_accepts"]), (1.0, 1.0, 0), s)
            self.assertEqual((r["multi-evidence"]["coverage"], r["multi-evidence"]["precision"]), (0.0, None))
            u = r["unanswerable"]
            self.assertEqual((u["false_accepts"], u["correct_abstentions"], u["rows"]), (0, u["abstentions"], 4))
            self.assertGreater(u["abstentions"], 0)
            self.assertGreater(u["answers"], 0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                verifier_eval.main(raws + ["--config", str(DEV_CONFIG)])
            self.assertEqual(json.loads(buf.getvalue()), r)


class DevConfig(unittest.TestCase):
    def test_dev_config_arms_tasks_and_context_fit(self):
        cfg = json.loads(DEV_CONFIG.read_text("utf-8"))
        arms = {a["label"]: a for a in cfg["arms"]}
        self.assertEqual(list(arms), ["direct", "refine3", "sc8", "escalate"])
        self.assertEqual((arms["direct"]["strategy"], arms["refine3"]["rounds"], arms["sc8"]["n"]), ("direct", 3, 8))
        self.assertEqual(arms["escalate"]["strategy"], "escalate")  # placeholder: the strategy is written elsewhere
        d = runner.load_domain(cfg["domain"], cfg["domain_options"])
        self.assertEqual(d.verification, "provenance")
        tasks = runner.load_tasks(cfg["tasks"])
        self.assertEqual(len(tasks), 6 * sum(x["count"] for x in cfg["tasks"]["documents"]))
        self.assertEqual({t.meta["stratum"] for t in tasks}, set(STRATUM.values()))
        self.assertEqual({t.meta["distractors"] for t in tasks}, {1, 3})
        max_out = max(a["gen"]["max_tokens"] for a in cfg["arms"])
        for t in tasks:
            est = sum(estimate_tokens(m["content"]) for m in d.solve_messages(t.public(), True)) + 400
            self.assertLessEqual(est + max_out, cfg["model"]["num_ctx"], t.id)
            self.assertTrue(all(f"[{i}]" in t.prompt for i in t.gold["evidence"]), t.id)  # gold evidence is in the passages


if __name__ == "__main__":
    unittest.main()
