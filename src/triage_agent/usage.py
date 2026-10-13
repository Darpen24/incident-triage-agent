"""Counts model calls, tokens and latency. Prices are optional."""
from __future__ import annotations

import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


class UsageTracker(BaseCallbackHandler):
    def __init__(self, price_per_1k_input: float = 0.0, price_per_1k_output: float = 0.0):
        self.price_in = price_per_1k_input
        self.price_out = price_per_1k_output
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.latencies: list[float] = []
        self._started: dict[UUID, float] = {}

    def on_chat_model_start(self, serialized: dict, messages: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self.calls += 1
        self._started[run_id] = time.perf_counter()

    def on_llm_start(self, serialized: dict, prompts: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self.calls += 1
        self._started[run_id] = time.perf_counter()

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        started = self._started.pop(run_id, None)
        if started is not None:
            self.latencies.append(time.perf_counter() - started)
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if usage:
                    self.input_tokens += usage.get("input_tokens", 0)
                    self.output_tokens += usage.get("output_tokens", 0)

    def summary(self) -> dict:
        cost = self.input_tokens / 1000 * self.price_in + self.output_tokens / 1000 * self.price_out
        average = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
        return {
            "llm_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost": round(cost, 6),
            "avg_latency_s": round(average, 4),
        }
