"""Checkpointing and resume behaviour of the APCR runner (offline, scripted model)."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from apcr import checkpoint as ckpt
from apcr import run as runner
from apcr.models import ScriptedModel

CFG = dict(name="t", model=dict(backend="ollama", name="unused"), domain="math",
           tasks=dict(source="generate", per_cell=1, seed=3, families=["modpow"], levels=[1, 2, 3]),
           arms=[dict(label="direct", strategy="direct"), dict(label="sc3", strategy="independent_sampling", n=3)])


def model():
    return ScriptedModel(lambda m, t, s: "Final answer: 1")


class Checkpoint(unittest.TestCase):
    def test_crash_mid_run_then_resume_completes_without_duplicates(self):
        m = model()
        calls = {"n": 0}
        real = m.chat

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 5:
                raise KeyboardInterrupt  # simulated interruption mid-run
            return real(*a, **k)
        m.chat = flaky
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(KeyboardInterrupt):
                runner.execute(CFG, model=m, out=d)
            ev = [json.loads(l)["event"] for l in (Path(d) / "events.jsonl").read_text().splitlines()]
            self.assertEqual(ev, ["start", "stopped"])
            self.assertFalse((Path(d) / "run.lock").exists())
            r = runner.execute(CFG, model=model(), out=d)
            self.assertEqual((r["direct"]["n"], r["sc3"]["n"]), (3, 3))
            ids = [json.loads(l)["id"] for l in (Path(d) / "sc3" / "raw.jsonl").read_text().splitlines()]
            self.assertEqual(len(ids), len(set(ids)))
            ev = [json.loads(l)["event"] for l in (Path(d) / "events.jsonl").read_text().splitlines()]
            self.assertEqual(ev[-2:], ["resume", "complete"])

    def test_truncated_last_line_is_quarantined_and_rerun(self):
        with tempfile.TemporaryDirectory() as d:
            runner.execute(CFG, model=model(), out=d)
            raw = Path(d) / "direct" / "raw.jsonl"
            lines = raw.read_text().splitlines()
            raw.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:40])  # last row cut mid-write
            r = runner.execute(CFG, model=model(), out=d)
            self.assertEqual(r["direct"]["n"], 3)
            self.assertTrue((Path(d) / "direct" / "raw.jsonl.truncated-1").exists())
            self.assertIn("truncated_line_quarantined", (Path(d) / "direct" / "events.jsonl").read_text())

    def test_malformed_line_in_the_middle_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "raw.jsonl"
            p.write_text('{"id": "a"}\nnot json\n{"id": "b"}\n')
            with self.assertRaises(SystemExit):
                ckpt.read_rows(p)

    def test_live_lock_refuses_and_stale_lock_is_taken_over(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "run.lock").write_text(str(os.getppid()))  # a live process that is not us
            with self.assertRaises(SystemExit):
                ckpt.lock(Path(d))
            (Path(d) / "run.lock").write_text("999999")  # almost surely not a live pid
            ckpt.lock(Path(d))
            self.assertIn("stale_lock_taken_over", (Path(d) / "events.jsonl").read_text())

    def test_protocol_records_code_commit(self):
        with tempfile.TemporaryDirectory() as d:
            runner.execute(CFG, model=model(), out=d)
            p = json.loads((Path(d) / "direct" / "protocol.json").read_text())
            self.assertIn("code_commit", p)


if __name__ == "__main__":
    unittest.main()
