"""Model adapter interface plus a deterministic echo/fault-injection adapter for testing."""
from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..schemas import Example, GenerationConfig


class RateLimitError(RuntimeError):
    """Raised by adapters on HTTP 429 / quota errors; the runner retries with backoff."""


class MalformedResponseError(RuntimeError):
    pass


@dataclass
class ModelInput:
    example: Example
    system: str
    prompt: str

    @property
    def messages(self) -> list[dict]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.prompt}]


@dataclass
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelAdapter(ABC):
    name: str = "adapter"
    revision: str = "unversioned"

    @abstractmethod
    def generate(self, inp: ModelInput, gen: GenerationConfig, sample_index: int = 0) -> Generation: ...

    def describe(self) -> dict:
        return {"name": self.name, "revision": self.revision, "adapter": type(self).__name__}


class EchoAdapter(ModelAdapter):
    """Returns the question text. Supports fault injection for runner tests:
    `fail_ids` raise errors, `rate_limit_once` raises a RateLimitError on the first call per id,
    `sleep_s` delays every call (for timeout tests)."""

    def __init__(self, fail_ids=(), rate_limit_once=(), sleep_s: float = 0.0, fixed: str | None = None):
        self.name, self.revision = "echo", "echo-v1"
        self.fail_ids, self.rate_limit_once = set(fail_ids), set(rate_limit_once)
        self.sleep_s, self.fixed = sleep_s, fixed
        self._seen: set[str] = set()

    def generate(self, inp, gen, sample_index=0):
        eid = inp.example.example_id
        if self.sleep_s:
            time.sleep(self.sleep_s)
        if eid in self.fail_ids:
            raise RuntimeError("injected failure")
        if eid in self.rate_limit_once and eid not in self._seen:
            self._seen.add(eid)
            raise RateLimitError("429 injected")
        text = self.fixed if self.fixed is not None else inp.example.input
        return Generation(text=text, input_tokens=len(inp.prompt.split()), output_tokens=len(text.split()))


def sample_rng(gen: GenerationConfig, example_id: str, sample_index: int) -> random.Random:
    """Per-example RNG so stochastic runs are reproducible and independent of thread scheduling."""
    return random.Random(f"{gen.seed}:{sample_index}:{example_id}")
