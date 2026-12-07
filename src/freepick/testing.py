"""Fake OpenAI-compatible provider with models of known quality.

Used by freepick's own CI self-eval and handy for users who want to test task
files, graders or agent code without spending quota:

    from freepick.testing import FakeProvider
    fake = FakeProvider.for_task(task)          # answers come from task.examples
    svc = EvalService(fake.config(), transport=fake.transport(), use_cache=False)

Model ids encode behaviour:
  oracle            always correct, fast
  noisy-<pct>       correct on <pct>% of examples (deterministic per input)
  slow              always correct, ~<delay> s latency
  flaky             first call per input gets 429, then correct
  wrong             always a wrong answer
  dead              404 on every chat call
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from .dataset import Task

DEFAULT_MODELS = ["oracle", "noisy-70", "slow", "flaky", "wrong", "dead"]


def _bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 100


@dataclass
class FakeProvider:
    answers: dict[str, Any]  # user input -> expected
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    name: str = "fake"
    slow_delay: float = 0.05
    judge_score: int = 8
    calls: int = 0
    _seen: set[str] = field(default_factory=set)

    @classmethod
    def for_task(cls, *tasks: Task, **kw: Any) -> FakeProvider:
        answers: dict[str, Any] = {}
        for t in tasks:
            answers.update({e.input: e.expected for e in t.examples if e.input is not None})
        return cls(answers=answers, **kw)

    def config(self, rpm: int = 6000) -> dict[str, Any]:
        return {
            "custom_providers": [
                {"name": self.name, "base_url": "http://fake.local/v1", "keys": ["fake-key"], "rpm": rpm}
            ],
            "providers": {
                n: {"enabled": False} for n in ("openrouter", "nvidia", "groq", "cerebras", "mistral", "gemini")
            },
        }

    def refs(self) -> list[str]:
        return [f"{self.name}/{m}" for m in self.models]

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    # ------------------------------------------------------------------
    def _render(self, expected: Any) -> str:
        if isinstance(expected, (dict, list)):
            return json.dumps(expected)
        return "" if expected is None else str(expected)

    def _wrong(self, expected: Any) -> str:
        if isinstance(expected, dict):
            return json.dumps({k: "zzz" for k in expected})
        return "I am not sure."

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200, json={"data": [{"id": m} for m in self.models] + [{"id": "text-embedding-fake"}]}
            )
        body = json.loads(request.content)
        model = body["model"]
        user = next((m["content"] for m in reversed(body["messages"]) if m["role"] == "user"), "")

        if "You are grading an AI assistant" in user:  # judge calls
            ref = user.split("REFERENCE (may be a description of a good answer, or empty):")[1].split(
                "ASSISTANT ANSWER:"
            )[0]
            answer = user.split("ASSISTANT ANSWER:")[1].split("Score the answer")[0]
            ref_text = json.loads(ref.strip()) if ref.strip() else ""
            good = bool(ref_text) and str(ref_text).strip() in answer
            score = self.judge_score if good else 2
            return _ok(json.dumps({"score": score, "reason": "fake judge"}))
        if m := re.search(r"Write (\d+) NEW examples", user):  # teacher draft calls
            n = int(m.group(1))
            items = [
                {"input": f"generated input {i} for {model}", "expected": {"label": f"L{i % 3}"}} for i in range(n)
            ]
            return _ok(json.dumps(items))
        if "Label each input below" in user:  # teacher label calls
            inputs = json.loads(user.split("(no extra text):")[1])
            agree = model.endswith("oracle")
            return _ok(json.dumps([self.answers.get(x, {"label": "L0" if agree else "L9"}) for x in inputs]))

        expected = self.answers.get(user)
        if model == "dead":
            return httpx.Response(404, json={"error": "model not found"})
        if model == "flaky" and user not in self._seen:
            self._seen.add(user)
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": "rate limited"})
        if model == "slow":
            await asyncio.sleep(self.slow_delay)
        if model == "wrong":
            return _ok(self._wrong(expected))
        if model.startswith("noisy-"):
            pct = int(model.split("-")[1])
            return _ok(self._render(expected) if _bucket(user) < pct else self._wrong(expected))
        return _ok(
            f"<think>let me reason</think>\n```json\n{self._render(expected)}\n```"
            if isinstance(expected, dict)
            else self._render(expected)
        )


def _ok(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )
