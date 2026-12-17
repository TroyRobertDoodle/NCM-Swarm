"""Domain interface. Strategies are domain-agnostic: everything task-specific (prompts, answer extraction,
equivalence, ground-truth-free verification, scoring) lives in a Domain.

Separation rule: a Task's `gold` (and any hidden tests) is only ever read by `Domain.score`, which the runner calls
after a strategy has finished. Strategies receive `Task.public()`, which has no gold.
"""
from dataclasses import dataclass, field


@dataclass
class Task:
    id: str
    prompt: str
    gold: object = None                     # hidden from strategies
    meta: dict = field(default_factory=dict)
    public_data: dict = field(default_factory=dict)  # e.g. development tests for code: visible to strategies

    def public(self) -> "PublicTask":
        return PublicTask(self.id, self.prompt, dict(self.meta), dict(self.public_data))


@dataclass(frozen=True)
class PublicTask:
    id: str
    prompt: str
    meta: dict
    public_data: dict


@dataclass
class Candidate:
    answer: object                          # canonical answer (None if none could be extracted)
    text: str                               # raw model output
    note: dict = field(default_factory=dict)  # structured "concept" message: key facts, method, check expression ...
    verified: bool | None = None            # ground-truth-free verification result (None = not run / not applicable)
    verify_detail: str = ""
    worker: str = ""


class Domain:
    name = "abstract"

    # --- prompts (each returns a chat message list) ---
    def solve_messages(self, task: PublicTask, structured: bool) -> list[dict]:
        raise NotImplementedError

    def refine_messages(self, task: PublicTask, previous: Candidate) -> list[dict]:
        raise NotImplementedError

    def exchange_messages(self, task: PublicTask, digest: str) -> list[dict]:
        raise NotImplementedError

    # --- parsing and checking ---
    def extract(self, text: str, structured: bool) -> Candidate:
        raise NotImplementedError

    def key(self, answer) -> object:
        """Hashable canonical form used for voting; equal keys mean equivalent answers."""
        return answer

    def verify(self, task: PublicTask, cand: Candidate) -> tuple[bool | None, str]:
        """Ground-truth-free check (no gold). Return (None, reason) when no check is possible."""
        return None, "no verifier"

    def program_answer(self, cand: Candidate):
        """Answer computed by executing the candidate's own program/derivation (program-aided answering), or None."""
        return None

    def score(self, task: Task, answer) -> bool:
        raise NotImplementedError
