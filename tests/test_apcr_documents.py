"""Offline tests for the APCR long-document domain (no model, no network): generator, retrieval, domain, runner.
Run: python -m unittest tests.test_apcr_documents"""
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from apcr import run as runner
from apcr.domain import Task
from apcr.domains.documents import ABSTAIN, DocumentDomain, load_tasks, numbers, supported
from apcr.domains.documents.generator import generate, generate_document
from apcr.domains.documents.measure import measure
from apcr.domains.documents.retrieval import (BM25, build_context, chunks, context_tokens, estimate_tokens, iterative_context, render,
                                              salient_terms, segment, topk_context)
from apcr.models import ScriptedModel
from apcr.strategies import APCR, Direct, IndependentSampling

TYPES = {"single_hop", "multi_hop", "temporal", "contradiction", "aggregation", "unanswerable"}
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "apcr" / "documents-pilot-qwen8b.json"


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


if __name__ == "__main__":
    unittest.main()
