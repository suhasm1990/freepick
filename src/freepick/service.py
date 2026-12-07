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
from .providers import Provider, load_config, resolve_providers
from .report import write_outputs
from .runner import Runner
from .scoring import Weights, build_chain, score_runs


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
    out_root: Path = Path("freepick-out")
    allow_unreviewed: bool = False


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
        self, include: str | None = None, exclude: str | None = None, max_per_provider: int | None = None
    ) -> tuple[list[ModelRef], dict[str, str]]:
        key = (include, exclude, max_per_provider)
        if key not in self._discovered:
            self._discovered[key] = await discover(
                self.providers,
                include=include,
                exclude=exclude,
                max_per_provider=max_per_provider,
                transport=self.transport,
            )
        return self._discovered[key]

    # ------------------------------------------------------------------- eval
    async def run_task(self, task: Task | str | Path, opts: RunOptions | None = None) -> dict[str, Any]:
        opts = opts or RunOptions()
        task = task if isinstance(task, Task) else load_task(task)
        if not task.examples:
            raise ValueError(f"{task.name}: no examples. Try `freepick gen` first.")
        if task.unreviewed and not opts.allow_unreviewed:
            raise ValueError(
                f"{task.name}: {len(task.unreviewed)} unreviewed examples. "
                "Run `freepick review` or pass --allow-unreviewed."
            )
        candidates = task.extra.get("models")
        if opts.models:
            refs = list(opts.models)
        elif candidates:
            refs = list(candidates)
        else:
            found, errors = await self.discover(opts.include, opts.exclude, opts.max_per_provider)
            for p, e in errors.items():
                self._emit(f"  ! discovery failed for {p}: {e[:120]}")
            refs = [m.ref for m in found]
        if not refs:
            raise ValueError("no candidate models: add API keys or pass --models")

        runs = await self.runner.run(task, refs, probe=opts.probe, judge_ref=opts.judge)
        scores = score_runs(
            runs, pass_threshold=task.pass_threshold, weights=opts.weights, min_quality=opts.min_quality
        )
        chain = build_chain(scores, size=opts.chain_size)
        out_dir = opts.out_root / task.name
        paths = write_outputs(
            out_dir,
            task,
            runs,
            scores,
            chain,
            self.providers,
            {"weights": vars(opts.weights), "examples": len(task.examples)},
        )
        return {
            "task": task.name,
            "best": chain[0].ref if chain else None,
            "chain": [c.ref for c in chain],
            "leaderboard": [s.to_dict() for s in scores[:10]],
            "models_tested": len(refs),
            "files": {k: str(v) for k, v in paths.items()},
        }

    async def run_many(self, tasks: list[str | Path | Task], opts: RunOptions | None = None) -> list[dict[str, Any]]:
        """Evaluate several tasks at once over the shared provider clients."""

        async def safe(t):
            try:
                return await self.run_task(t, opts)
            except Exception as e:
                return {"task": str(getattr(t, "name", t)), "error": str(e)}

        return list(await asyncio.gather(*(safe(t) for t in tasks)))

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
