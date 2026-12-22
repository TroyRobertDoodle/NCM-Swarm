"""Computational-budget accounting. Every model call goes through a Ledger, so aggregate spend (tokens, calls,
model compute time) is measured, not only wall-clock. Limits are hard: a call that would start after a limit is
reached raises BudgetExceeded before the model is invoked."""
import threading
import time
from dataclasses import dataclass, field


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    max_calls: int | None = None
    max_tokens: int | None = None          # prompt + completion tokens, summed over all calls
    max_completion_tokens: int | None = None
    max_wall_s: float | None = None


@dataclass
class Ledger:
    budget: Budget = field(default_factory=Budget)
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_ms: float = 0.0                  # backend-reported compute time, summed (aggregate cost, not latency)
    events: list = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)

    def __post_init__(self):
        self._lock = threading.Lock()

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def wall_s(self) -> float:
        return time.perf_counter() - self.started

    def remaining_tokens(self) -> int | None:
        return None if self.budget.max_tokens is None else self.budget.max_tokens - self.tokens

    def check(self, reserve_calls: int = 1):
        b = self.budget
        with self._lock:
            if b.max_calls is not None and self.calls + reserve_calls > b.max_calls:
                raise BudgetExceeded(f"calls {self.calls}+{reserve_calls} > {b.max_calls}")
            if b.max_tokens is not None and self.tokens >= b.max_tokens:
                raise BudgetExceeded(f"tokens {self.tokens} >= {b.max_tokens}")
            if b.max_completion_tokens is not None and self.completion_tokens >= b.max_completion_tokens:
                raise BudgetExceeded(f"completion tokens {self.completion_tokens} >= {b.max_completion_tokens}")
            if b.max_wall_s is not None and self.wall_s >= b.max_wall_s:
                raise BudgetExceeded(f"wall {self.wall_s:.1f}s >= {b.max_wall_s}s")

    def record(self, role: str, completion) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += completion.prompt_tokens
            self.completion_tokens += completion.completion_tokens
            self.model_ms += completion.model_ms
            self.events.append(dict(role=role, prompt_tokens=completion.prompt_tokens, completion_tokens=completion.completion_tokens,
                                    model_ms=round(completion.model_ms, 3), latency_ms=round(completion.latency_ms, 3),
                                    t=round(self.wall_s, 4)))

    def summary(self) -> dict:
        return dict(calls=self.calls, prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens, tokens=self.tokens,
                    model_ms=round(self.model_ms, 3), wall_ms=round(1000 * self.wall_s, 3))
