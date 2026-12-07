"""Shared engine behind the CLI, MCP server and HTTP endpoint.

One EvalService owns one ProviderClient per provider, so many evals can run in
parallel while still respecting each key's rate limit.
"""

from __future__ import annotations

import asyncio
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .cache import Cache
from .dataset import Example, Task, load_task
from .discovery import ModelRef, discover
from .gen import gen_draft, gen_label, gen_rules
from .pricing import Budget, Catalog, estimate_tokens, fetch_catalog
from .providers import Provider, load_config, resolve_providers
from .report import write_outputs
from .runner import Runner, current_budget
from .scoring import Weights, best_value, build_chain, score_runs


@dataclass
class RunOptions:
    models: list[str] | None = None  # explicit refs; otherwise discovery
    include: str | None = None
    exclude: str | None = None
    max_per_provider: int | None = 8
    judge: str | None = None
    probe: int = 2
    weights: Weights = field(default_factory=Weights)
    min_quality: float = 0.3  # models below this never enter the chain
    chain_size: int = 3
    out_root: Path = Path("modelpick-out")
    allow_unreviewed: bool = False
    tiers: tuple[str, ...] = ("free",)  # ("free",) | ("paid",) | ("free", "paid")
    budget_usd: float = 1.0  # hard cap on paid spend for the whole run
    optimize: str = "quality"  # quality | value (cheapest model within value_margin of the best)
    value_margin: float = 0.02


@dataclass
class Job:
    id: str
    kind: str
    label: str
    status: str = "running"  # running | done | error
    started: float = field(default_factory=time.time)
    finished: float | None = None
    log: list[str] = field(default_factory=list)
    result: Any = None
    error: str = ""

    def summary(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "elapsed_s": round((self.finished or time.time()) - self.started, 1),
            "recent_log": self.log[-8:],
            "error": self.error,
        }


class EvalService:
    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        concurrency: int = 4,
        use_cache: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config if config is not None else load_config()
        self.providers: list[Provider] = resolve_providers(self.config)
        self.transport = transport
        self._progress = progress or (lambda _m: None)
        self.cache = Cache() if use_cache else None
        self.runner = Runner(
            self.providers, concurrency=concurrency, cache=self.cache, transport=transport, progress=self._emit
        )
        self._discovered: dict[tuple, tuple[list[ModelRef], dict[str, str]]] = {}
        self._price_catalog: Catalog | None = None
        self.catalog_transport: httpx.AsyncBaseTransport | None = None  # tests inject a fake catalog
        self.jobs: dict[str, Job] = {}
        self._current_job: Job | None = None

    def _emit(self, msg: str) -> None:
        self._progress(msg)
        for job in self.jobs.values():  # fan progress into running jobs' logs
            if job.status == "running" and (f"[{job.label}]" in msg or not msg.startswith("  [")):
                job.log.append(msg)

    async def aclose(self) -> None:
        await self.runner.aclose()
        if self.cache:
            self.cache.close()

    # -------------------------------------------------------------- discovery
    async def discover(
        self,
        include: str | None = None,
        exclude: str | None = None,
        max_per_provider: int | None = None,
        tiers: tuple[str, ...] = ("free",),
    ) -> tuple[list[ModelRef], dict[str, str]]:
        key = (include, exclude, max_per_provider, tuple(sorted(tiers)))
        if key not in self._discovered:
            found, errors = await discover(
                self.providers,
                tiers=tiers,
                include=include,
                exclude=exclude,
                max_per_provider=max_per_provider,
                transport=self.transport,
            )
            found = await self._fill_prices(found)
            self._discovered[key] = (found, errors)
        return self._discovered[key]

    async def _catalog(self) -> Catalog:
        if self._price_catalog is None:
            self._price_catalog = await fetch_catalog(self.catalog_transport)
        return self._price_catalog

    async def _fill_prices(self, refs: list[ModelRef]) -> list[ModelRef]:
        """Price paid models (config > provider > public catalog); drop paid ones we can't price."""
        out = []
        for r in refs:
            if r.tier == "paid" and r.price is None:
                price = (await self._catalog()).lookup(r.provider, r.model)
                if price is None:
                    self._emit(f"  ! skipping {r.ref}: no known price (add it under prices: in modelpick.yaml)")
                    continue
                r = ModelRef(r.provider, r.model, r.tier, price)
            self.runner.pricebook.set(r.ref, r.tier, r.price)
            out.append(r)
        return out

    async def classify(self, refs: list[str]) -> None:
        """Tier + price for explicitly named models (e.g. --models, judges, teachers)."""
        pmap = {p.name: p for p in self.providers}
        known = {m.ref for found, _ in self._discovered.values() for m in found}
        for ref in refs:
            if ref in known:
                continue  # discovery already priced it
            m = ModelRef.parse(ref)
            spec = pmap[m.provider].spec if m.provider in pmap else None
            if spec is None or spec.tier == "free":
                tier = "free"
            elif spec.tier == "mixed":
                tier = "free" if m.model.endswith(":free") else "paid"
            else:
                tier = "paid"
            price = (0.0, 0.0) if tier == "free" else (spec.prices.get(m.model) if spec else None)
            if tier == "paid" and price is None:
                price = (await self._catalog()).lookup(m.provider, m.model)
            self.runner.pricebook.set(ref, tier, price)

    # ------------------------------------------------------------------- eval
    async def _prepare(self, task: Task | str | Path, opts: RunOptions) -> tuple[Task, list[str]]:
        task = task if isinstance(task, Task) else load_task(task)
        if not task.examples:
            raise ValueError(f"{task.name}: no examples. Try `modelpick gen` first.")
        if task.unreviewed and not opts.allow_unreviewed:
            raise ValueError(
                f"{task.name}: {len(task.unreviewed)} unreviewed examples. "
                "Run `modelpick review` or pass --allow-unreviewed."
            )
        explicit = opts.models or task.extra.get("models")
        if explicit:
            refs = list(explicit)
        else:
            found, errors = await self.discover(opts.include, opts.exclude, opts.max_per_provider, opts.tiers)
            for p, e in errors.items():
                self._emit(f"  ! discovery failed for {p}: {e[:120]}")
            refs = [m.ref for m in found]
        if not refs:
            hint = "add API keys (e.g. OPENAI_API_KEY) or" if "paid" in opts.tiers else "add API keys or"
            raise ValueError(f"no candidate models: {hint} pass --models")
        extra = [r for r in [opts.judge or task.extra.get("judge")] if r]
        await self.classify(refs + extra)
        return task, refs

    def estimate_cost(self, plans: list[tuple[Task, list[str]]], opts: RunOptions) -> float:
        """Typical spend for the run: prompt + expected-size answer per call, x1.5 safety."""
        total = 0.0
        pb = self.runner.pricebook
        for task, refs in plans:
            judge = opts.judge or task.extra.get("judge")
            for ex in task.examples:
                tin = estimate_tokens(task.system + str(ex.input or ex.messages))
                tout = min(int(task.params.get("max_tokens") or 512), max(50, estimate_tokens(str(ex.expected)) * 2))
                for ref in refs:
                    total += pb.cost(ref, {}, tin, tout)
                    if judge and pb.tier(judge) == "paid":
                        total += pb.cost(judge, {}, tin + tout + 300, 120)
        return total * 1.5

    async def _execute(self, task: Task, refs: list[str], opts: RunOptions) -> dict[str, Any]:
        runs = await self.runner.run(task, refs, probe=opts.probe, judge_ref=opts.judge)
        scores = score_runs(
            runs, pass_threshold=task.pass_threshold, weights=opts.weights, min_quality=opts.min_quality
        )
        chain = build_chain(scores, size=opts.chain_size, optimize=opts.optimize, margin=opts.value_margin)
        value = best_value(scores, opts.value_margin)
        spent = sum(s.spent_usd for s in scores)
        out_dir = opts.out_root / task.name
        paths = write_outputs(
            out_dir,
            task,
            runs,
            scores,
            chain,
            self.providers,
            {
                "weights": vars(opts.weights),
                "examples": len(task.examples),
                "tiers": list(opts.tiers),
                "spent_usd": round(spent, 4),
                "best_value": value.ref if value else None,
            },
        )
        return {
            "task": task.name,
            "best": chain[0].ref if chain else None,
            "best_value": value.ref if value else None,
            "chain": [c.ref for c in chain],
            "leaderboard": [s.to_dict() for s in scores[:10]],
            "models_tested": len(refs),
            "tiers": list(opts.tiers),
            "spent_usd": round(spent, 4),
            "files": {k: str(v) for k, v in paths.items()},
        }

    async def run_task(self, task: Task | str | Path, opts: RunOptions | None = None) -> dict[str, Any]:
        [res] = await self.run_many([task], opts, raise_errors=True)
        return res

    async def run_many(
        self, tasks: list[str | Path | Task], opts: RunOptions | None = None, *, raise_errors: bool = False
    ) -> list[dict[str, Any]]:
        """Evaluate several tasks at once over the shared provider clients and one budget."""
        opts = opts or RunOptions()
        plans: list[tuple[Task, list[str]] | dict[str, Any]] = []
        for t in tasks:
            try:
                plans.append(await self._prepare(t, opts))
            except Exception as e:
                if raise_errors:
                    raise
                plans.append({"task": str(getattr(t, "name", t)), "error": str(e)})
        ready = [p for p in plans if isinstance(p, tuple)]
        est = self.estimate_cost(ready, opts)
        if est > 0:
            self._emit(f"Estimated paid spend: ~${est:.3f} (budget ${opts.budget_usd:.2f})")
            if est > opts.budget_usd:
                msg = (
                    f"estimated cost ${est:.3f} exceeds --budget ${opts.budget_usd:.2f}. Raise --budget, "
                    "lower --max-per-provider, pass fewer --models, or use fewer examples."
                )
                if raise_errors:
                    raise ValueError(msg)
                return [{"task": (p[0].name if isinstance(p, tuple) else p["task"]), "error": msg} for p in plans]
        budget = Budget(opts.budget_usd)
        token = current_budget.set(budget)

        async def safe(plan):
            if isinstance(plan, dict):
                return plan
            try:
                return await self._execute(plan[0], plan[1], opts)
            except Exception as e:
                if raise_errors:
                    raise
                return {"task": plan[0].name, "error": str(e)}

        try:
            results = list(await asyncio.gather(*(safe(p) for p in plans)))
        finally:
            current_budget.reset(token)
        if budget.refused:
            self._emit(f"  ! budget reached: {budget.refused} paid calls were not sent")
        return results

    # ---------------------------------------------------------- data creation
    async def generate(
        self,
        task_path: str | Path,
        mode: str,
        *,
        n: int = 20,
        teachers: list[str] | None = None,
        inputs: list[str] | None = None,
        focus: str = "",
        seed: int | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        task = load_task(task_path)
        teachers = teachers or ([task.extra["teacher"]] if task.extra.get("teacher") else [])
        if mode == "rules":
            new = gen_rules(task, n, seed=seed)
        elif mode in ("draft", "label"):
            if not teachers:
                raise ValueError("draft/label need at least one teacher model (provider/model)")
            chat = self.runner.chat_text
            new = (
                await gen_draft(chat, task, n, teachers, focus=focus)
                if mode == "draft"
                else await gen_label(chat, task, inputs or [], teachers)
            )
        else:
            raise ValueError(f"unknown mode {mode!r}")
        task.examples.extend(new)
        if save:
            task.save()
        disagreements = sum(1 for e in new if e.meta.get("agreement") is False)
        return {
            "task": task.name,
            "added": len(new),
            "total": len(task.examples),
            "unreviewed": len(task.unreviewed),
            "disagreements": disagreements,
            "file": str(task.path),
            "sample": [e.to_dict() for e in new[:3]],
        }

    # ------------------------------------------------------------------- jobs
    def start_job(self, kind: str, label: str, coro_factory: Callable[[], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:8], kind=kind, label=label)
        self.jobs[job.id] = job

        async def wrapper():
            try:
                job.result = await coro_factory()
                job.status = "done"
            except Exception as e:
                job.status, job.error = "error", f"{e}"
                job.log.append(traceback.format_exc(limit=3))
            finally:
                job.finished = time.time()

        asyncio.get_running_loop().create_task(wrapper())
        return job


def review_queue(task: Task) -> list[Example]:
    """Unreviewed examples, disagreements first."""
    return sorted(task.unreviewed, key=lambda e: (e.meta.get("agreement") is not False,))
