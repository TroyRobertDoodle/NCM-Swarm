"""Backend adapters against a local fake server (no model, no network beyond loopback): request shape, token and
timing parsing, describe(), and the concurrency benchmark end to end."""
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from apcr.models import OllamaModel, OpenAICompatModel

SEEN = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(dict(models=[dict(name="qwen-local:latest", digest="abc123")]))
        elif self.path == "/api/version":
            self._send(dict(version="0.40.21"))
        elif self.path == "/api/ps":
            self._send(dict(models=[dict(name="qwen-local:latest", size_vram=123)]))
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, body))
        if self.path == "/api/chat":
            self._send(dict(message=dict(content="Final answer: 7"), prompt_eval_count=11, eval_count=4,
                            prompt_eval_duration=2_000_000, eval_duration=8_000_000, done_reason="stop"))
        elif self.path == "/api/show":
            self._send(dict(details=dict(quantization_level="Q4_K_M"), parameters="num_ctx 8192"))
        elif self.path == "/v1/chat/completions":
            self._send(dict(choices=[dict(message=dict(content="ok"), finish_reason="stop")], usage=dict(prompt_tokens=5, completion_tokens=2),
                            timings=dict(prompt_ms=1.5, predicted_ms=3.0)))
        else:
            self.send_error(404)


class Backends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_ollama_chat_and_describe(self):
        m = OllamaModel("qwen-local", self.url, think=False, num_ctx=4096)
        c = m.chat([dict(role="user", content="hi")], temperature=0.7, seed=3, max_tokens=50)
        self.assertEqual((c.text, c.prompt_tokens, c.completion_tokens), ("Final answer: 7", 11, 4))
        self.assertAlmostEqual(c.model_ms, 10.0)
        path, body = SEEN[-1]
        self.assertEqual(path, "/api/chat")
        self.assertEqual(body["options"], dict(temperature=0.7, seed=3, num_predict=50, num_ctx=4096))
        self.assertIs(body["think"], False)
        self.assertFalse(body["stream"])
        d = m.describe()
        self.assertEqual((d["model_digest"], d["server_version"]), ("abc123", "0.40.21"))

    def test_openai_compatible(self):
        c = OpenAICompatModel("x", self.url + "/v1").chat([dict(role="user", content="hi")])
        self.assertEqual((c.text, c.prompt_tokens, c.completion_tokens, c.model_ms), ("ok", 5, 2, 4.5))

    def test_concurrency_benchmark_runs(self):
        from apcr import bench_concurrency
        with tempfile.TemporaryDirectory() as d:
            bench_concurrency.main(["--host", self.url, "--out", str(Path(d) / "c"), "--requests", "4", "--levels", "1,2"])
            r = json.loads((Path(d) / "c" / "concurrency.json").read_text())
            self.assertEqual([x["concurrency"] for x in r["results"]], [1, 2])
            self.assertEqual(r["results"][1]["identical_outputs_vs_serial"], 4)


if __name__ == "__main__":
    unittest.main()
