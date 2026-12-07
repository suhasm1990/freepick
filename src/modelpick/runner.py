"""Run a task against many models: probe first, then the full set."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from .cache import Cache
from .dataset import Task
from .discovery import ModelRef
from .graders import Grader
from .llm import CallResult, ProviderClient
from .pricing import Budget, PriceBook, estimate_tokens
from .providers import Provider


@dataclass
class ExampleResult:
    example_id: str
    ok: bool
    score: float
    reason: str
    output: str
    latency_s: float
    rate_limited: int
    error: str = ""
    cached: bool = False
    cost_usd: float = 0.0


@dataclass
class ModelRun:
    ref: str
    status: str = "ok"  # ok | unavailable | skipped
    tier: str = "free"
    note: str = ""
    results: list[ExampleResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ref": self.ref, "status": self.status, "note": self.note, "results": [asdict(r) for r in self.results]}


ProgressFn = Callable[[str], None]

# Budget for the run in progress. A context variable (not a Runner attribute) so that
# parallel runs, e.g. several MCP jobs, each keep their own cap on the shared runner.
current_budget: contextvars.ContextVar[Budget | None] = contextvars.ContextVar("modelpick_budget", default=None)


class Runner:
    def __init__(
        self,
        providers: list[Provider],
        *,
        concurrency: int = 4,
        cache: Cache | None = None,
        judge_ref: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        progress: ProgressFn | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.providers = {p.name: p for p in providers}
        self.clients = {
            p.name: ProviderClient(p, concurrency=concurrency, transport=transport, timeout=timeout) for p in providers
        }
        self.cache = cache
        self.judge_ref = judge_ref
        self.progress = progress or (lambda _msg: None)
        self.pricebook = PriceBook()

    async def aclose(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self.clients.values()))

    async def call(self, ref: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> tuple[CallResult, bool]:
        m = ModelRef.parse(ref)
        client = self.clients.get(m.provider)
        if client is None:
            return CallResult(ok=False, error=f"no API key for provider {m.provider!r}"), False
        k = Cache.key(ref, messages, params) if self.cache else ""
        if self.cache and (hit := self.cache.get(k)):
            return CallResult(**hit), True
        paid = self.pricebook.tier(ref) == "paid"
        budget = current_budget.get()
        est_in = estimate_tokens(" ".join(str(x.get("content", "")) for x in messages))
        reserve = 0.0
        if paid:
            if self.pricebook.price(ref) is None:
                return CallResult(ok=False, error="no price known for paid model; add it under prices:"), False
            if budget is not None:
                reserve = self.pricebook.cost(ref, {}, est_in, int(params.get("max_tokens") or 1024))
                if not budget.try_reserve(reserve):
                    return CallResult(ok=False, error=f"budget ${budget.limit_usd:.2f} reached"), False
        try:
            res = await client.chat(m.model, messages, **params)
        finally:
            if reserve and budget is not None:
                budget.release(reserve)
        if paid and res.status is not None:  # a request reached the provider: count it
            res.cost_usd = self.pricebook.cost(ref, res.usage, est_in, estimate_tokens(res.text))
            if budget is not None:
                budget.add(res.cost_usd)
        if self.cache and res.ok:
            self.cache.put(k, asdict(res))
        return res, False

    def _judge_fn(self, ref: str):
        async def judge(messages: list[dict[str, Any]]) -> str:
            res, _ = await self.call(ref, messages, {"temperature": 0, "max_tokens": 300})
            if not res.ok:
                raise RuntimeError(f"judge call failed: {res.error}")
            return res.text

        return judge

    async def chat_text(self, ref: str, messages: list[dict[str, Any]], **params: Any) -> str:
        """Plain helper used by dataset generation (teachers)."""
        res, _ = await self.call(ref, messages, {"temperature": 0.7, "max_tokens": 4000, **params})
        if not res.ok:
            raise RuntimeError(f"{ref}: {res.error}")
        return res.text

    async def _run_example(self, grader: Grader, task: Task, ref: str, ex) -> ExampleResult:
        res, cached = await self.call(ref, task.messages_for(ex), task.params)
        if not res.ok:
            return ExampleResult(
                ex.id, False, 0.0, "", "", res.latency_s, res.rate_limited, res.error, cached, res.cost_usd
            )
        g = await grader.grade(task.grader_for(ex), res.text, ex)
        return ExampleResult(
            ex.id, True, g.score, g.reason, res.text, res.latency_s, res.rate_limited, "", cached, res.cost_usd
        )

    async def run(self, task: Task, refs: list[str], *, probe: int = 2, judge_ref: str | None = None) -> list[ModelRun]:
        """Probe each model with `probe` examples; drop dead ones; then run the rest."""
        judge_ref = judge_ref or task.extra.get("judge") or self.judge_ref
        grader = Grader(
            base_dir=task.path.parent if task.path else None,
            judge=self._judge_fn(judge_ref) if judge_ref else None,
        )
        probe_set, rest = task.examples[:probe], task.examples[probe:]
        runs = {ref: ModelRun(ref, tier=self.pricebook.tier(ref)) for ref in refs}

        async def probe_model(ref: str) -> None:
            run = runs[ref]
            run.results = list(await asyncio.gather(*(self._run_example(grader, task, ref, ex) for ex in probe_set)))
            if probe_set and not any(r.ok for r in run.results):
                run.status = "unavailable"
                run.note = run.results[0].error
                self.progress(f"  ✗ {ref}: {run.note[:90]}")
            else:
                self.progress(f"  ✓ {ref} reachable")

        self.progress(f"[{task.name}] Probing {len(refs)} models with {len(probe_set)} example(s)…")
        await asyncio.gather(*(probe_model(r) for r in refs))

        live = [r for r in refs if runs[r].status == "ok"]
        if rest and live:
            self.progress(f"[{task.name}] Running {len(rest)} more examples on {len(live)} models…")

            async def full(ref: str) -> None:
                more = await asyncio.gather(*(self._run_example(grader, task, ref, ex) for ex in rest))
                runs[ref].results.extend(more)
                done = runs[ref].results
                self.progress(f"  [{task.name}] {ref}: {sum(r.score for r in done) / len(done):.2f} avg score")

            await asyncio.gather(*(full(r) for r in live))
        return [runs[r] for r in refs]
