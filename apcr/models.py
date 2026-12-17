"""Unified model interface. A backend turns a list of chat messages into a Completion with token counts and
timings. All logical agents share one backend object (one model instance); concurrency is the backend's concern.

Backends:
  OllamaModel      local Ollama server (/api/chat), e.g. the installed Qwen3 8B Q4_K_M
  OpenAICompatModel any OpenAI-compatible /v1/chat/completions server (llama.cpp server, vLLM under WSL)
  ScriptedModel    deterministic test double: answers come from a function of the prompt
"""
import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float            # wall time of this call as seen by the client
    model_ms: float              # backend-reported compute time (prompt eval + generation); == latency if unknown
    raw: dict = field(default_factory=dict)


class Model:
    name = "abstract"

    def chat(self, messages: list[dict], *, temperature: float = 0.0, seed: int = 0, max_tokens: int = 512,
             stop: list[str] | None = None) -> Completion:
        raise NotImplementedError

    def describe(self) -> dict:
        return dict(backend=type(self).__name__, name=self.name)


def _post(url: str, body: dict, timeout: float, attempts: int = 3) -> dict:
    """POST with a bounded retry for transport failures (server restart, dropped connection). A failed attempt returns no
    tokens, so the ledger is unaffected; HTTP errors with a response (4xx/5xx) are not retried."""
    import urllib.error
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for k in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if k == attempts - 1:
                raise
            time.sleep(5 * (k + 1))


class OllamaModel(Model):
    def __init__(self, name: str, host: str = "http://127.0.0.1:11434", think: bool | None = False, timeout: float = 600,
                 num_ctx: int | None = None, keep_alive: str = "30m"):
        self.name, self.host, self.think, self.timeout, self.num_ctx, self.keep_alive = name, host.rstrip("/"), think, timeout, num_ctx, keep_alive

    def chat(self, messages, *, temperature=0.0, seed=0, max_tokens=512, stop=None):
        opts = dict(temperature=temperature, seed=seed, num_predict=max_tokens)
        if self.num_ctx: opts["num_ctx"] = self.num_ctx
        if stop: opts["stop"] = stop
        body = dict(model=self.name, messages=messages, stream=False, options=opts, keep_alive=self.keep_alive)
        if self.think is not None: body["think"] = self.think
        t = time.perf_counter()
        r = _post(f"{self.host}/api/chat", body, self.timeout)
        lat = 1000 * (time.perf_counter() - t)
        model_ms = (r.get("prompt_eval_duration", 0) + r.get("eval_duration", 0)) / 1e6 or lat
        return Completion(r["message"]["content"], int(r.get("prompt_eval_count", 0)), int(r.get("eval_count", 0)), lat, model_ms,
                          {k: r.get(k) for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration", "done_reason")})

    def describe(self):
        d = super().describe()
        try:
            show = _post(f"{self.host}/api/show", dict(model=self.name), 30)
            d.update(digest=show.get("details", {}), parameters=show.get("parameters"), modified_at=show.get("modified_at"))
            tags = json.loads(urllib.request.urlopen(f"{self.host}/api/tags", timeout=30).read())
            d["model_digest"] = next((m.get("digest") for m in tags.get("models", []) if m.get("name") in (self.name, self.name + ":latest")), None)
            d["server_version"] = json.loads(urllib.request.urlopen(f"{self.host}/api/version", timeout=30).read()).get("version")
        except Exception as e:  # describe is best-effort metadata; a run still records the failure
            d["describe_error"] = repr(e)
        d.update(think=self.think, num_ctx=self.num_ctx)
        return d


class OpenAICompatModel(Model):
    def __init__(self, name: str, base_url: str = "http://127.0.0.1:8080/v1", timeout: float = 600):
        self.name, self.base_url, self.timeout = name, base_url.rstrip("/"), timeout

    def chat(self, messages, *, temperature=0.0, seed=0, max_tokens=512, stop=None):
        body = dict(model=self.name, messages=messages, temperature=temperature, seed=seed, max_tokens=max_tokens)
        if stop: body["stop"] = stop
        t = time.perf_counter()
        r = _post(f"{self.base_url}/chat/completions", body, self.timeout)
        lat = 1000 * (time.perf_counter() - t)
        u = r.get("usage", {})
        tm = r.get("timings", {})  # llama.cpp server extension
        model_ms = (tm.get("prompt_ms", 0) + tm.get("predicted_ms", 0)) or lat
        return Completion(r["choices"][0]["message"]["content"], int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), lat,
                          model_ms, dict(finish_reason=r["choices"][0].get("finish_reason")))


class ScriptedModel(Model):
    """Deterministic double for tests and dry runs. `fn(messages, temperature, seed) -> text`. Token counts are
    whitespace word counts, so budget logic is exercised exactly."""
    name = "scripted"

    def __init__(self, fn: Callable[[list, float, int], str], ms_per_token: float = 0.0):
        self.fn, self.ms_per_token, self.calls = fn, ms_per_token, 0

    def chat(self, messages, *, temperature=0.0, seed=0, max_tokens=512, stop=None):
        self.calls += 1
        text = self.fn(messages, temperature, seed)
        words = text.split()[:max_tokens]
        text = " ".join(words) if len(text.split()) > max_tokens else text
        p = sum(len(m["content"].split()) for m in messages)
        ms = self.ms_per_token * (p + len(words))
        return Completion(text, p, len(words), ms, ms)


def from_config(cfg: dict) -> Model:
    kind = cfg.get("backend", "ollama")
    if kind == "ollama":
        return OllamaModel(cfg["name"], cfg.get("host", "http://127.0.0.1:11434"), cfg.get("think", False), cfg.get("timeout", 600),
                           cfg.get("num_ctx"))
    if kind == "openai":
        return OpenAICompatModel(cfg["name"], cfg.get("base_url", "http://127.0.0.1:8080/v1"), cfg.get("timeout", 600))
    raise ValueError(f"unknown backend {kind}")
