"""MCP server so agents can pick models, run evals in parallel and build datasets.

    modelpick mcp                         # stdio (Claude Code, Claude Desktop, Cursor)
    modelpick mcp --http --port 8765      # streamable HTTP

Long evals run as background jobs: an agent can start several with
`start_eval`, keep working, and poll `job_status` / `job_result`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .client import ModelPick
from .dataset import load_task
from .providers import mask
from .scoring import Weights
from .service import EvalService, RunOptions, review_queue

INSTRUCTIONS = """modelpick benchmarks the LLMs reachable with the user's API keys (free tiers by
default; paid only when the user agrees to a budget) on a
specific task, then serves the winner with fallback.

Typical flow: list_providers -> (optional) generate_examples -> start_eval for one
or more task files (they run in parallel) -> poll job_status -> job_result ->
use ask(picked_file, input) or hand the chain to the user's app.
Never print API keys. Task files are YAML; see describe_task_format."""


def _tiers(tier: str) -> tuple[str, ...]:
    return {"free": ("free",), "paid": ("paid",), "all": ("free", "paid")}[tier]


def build_server(service: EvalService | None = None):
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:  # mcp < 2.0
        try:
            from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore
        except ImportError as e:
            raise SystemExit("MCP support needs: uv tool install 'modelpick[agents]'") from e

    svc_holder: dict[str, EvalService] = {}

    def svc() -> EvalService:
        if "s" not in svc_holder:
            svc_holder["s"] = service or EvalService()
        return svc_holder["s"]

    server = MCPServer(name="modelpick", instructions=INSTRUCTIONS)

    @server.tool()
    async def list_providers() -> dict[str, Any]:
        """Providers with usable API keys (keys masked)."""
        return {
            "providers": [
                {
                    "name": p.name,
                    "base_url": p.spec.base_url,
                    "keys": [mask(k) for k in p.keys],
                    "rpm_per_key": p.spec.rpm,
                }
                for p in svc().providers
            ]
        }

    @server.tool()
    async def discover_models(
        include: str | None = None,
        exclude: str | None = None,
        max_per_provider: int | None = None,
        tier: str = "free",
    ) -> dict[str, Any]:
        """List chat models reachable with the configured keys. tier: free | paid | all.
        include/exclude are regexes on model id. Paid models include $/1M token prices."""
        found, errors = await svc().discover(include, exclude, max_per_provider, _tiers(tier))
        return {
            "count": len(found),
            "models": [{"ref": m.ref, "tier": m.tier, "price_per_1m_tokens": m.price} for m in found],
            "errors": errors,
        }

    @server.tool()
    async def describe_task_format() -> str:
        """How to write a task YAML file (system prompt, grader, examples, generation spec)."""
        readme = Path(__file__).with_name("TASK_FORMAT.md")
        return readme.read_text() if readme.exists() else "See README: Task files"

    @server.tool()
    async def task_info(task_path: str) -> dict[str, Any]:
        """Summarize a task file: example count, grader, unreviewed count."""
        t = load_task(task_path)
        return {
            "name": t.name,
            "examples": len(t.examples),
            "unreviewed": len(t.unreviewed),
            "grader": t.grader,
            "params": t.params,
            "judge": t.extra.get("judge"),
            "has_rules_generator": bool((t.extra.get("gen") or {}).get("label")),
        }

    @server.tool()
    async def start_eval(
        task_paths: list[str],
        models: list[str] | None = None,
        include: str | None = None,
        exclude: str | None = None,
        max_per_provider: int = 8,
        judge: str | None = None,
        weights: str = "0.7,0.2,0.1",
        chain_size: int = 3,
        out_dir: str = "modelpick-out",
        allow_unreviewed: bool = False,
        tier: str = "free",
        budget_usd: float = 1.0,
        optimize: str = "quality",
    ) -> dict[str, Any]:
        """Start one background eval job per task file. All jobs run in parallel and share
        rate-limit pacing. tier: free | paid | all. budget_usd is a hard spend cap PER JOB
        (paid models only); confirm it with the user before using paid tiers.
        optimize: quality | value. Returns job ids; poll job_status, then job_result."""
        opts = RunOptions(
            models=models,
            include=include,
            exclude=exclude,
            max_per_provider=max_per_provider,
            judge=judge,
            weights=Weights.parse(weights),
            chain_size=chain_size,
            out_root=Path(out_dir),
            allow_unreviewed=allow_unreviewed,
            tiers=_tiers(tier),
            budget_usd=budget_usd,
            optimize=optimize,
        )
        jobs = []
        for p in task_paths:
            label = load_task(p).name
            job = svc().start_job("eval", label, lambda p=p: svc().run_task(p, opts))
            jobs.append({"job_id": job.id, "task": label})
        return {"started": jobs}

    @server.tool()
    async def job_status(job_id: str | None = None) -> dict[str, Any]:
        """Status of one job, or all jobs when job_id is omitted."""
        if job_id:
            job = svc().jobs.get(job_id)
            return job.summary() if job else {"error": f"no job {job_id}"}
        return {"jobs": [j.summary() for j in svc().jobs.values()]}

    @server.tool()
    async def job_result(job_id: str) -> dict[str, Any]:
        """Result of a finished job: best model, fallback chain, top-10 leaderboard, output files."""
        job = svc().jobs.get(job_id)
        if not job:
            return {"error": f"no job {job_id}"}
        if job.status == "running":
            return {"status": "running", "hint": "poll job_status"}
        return {"status": job.status, "error": job.error, "result": job.result}

    @server.tool()
    async def run_eval_now(
        task_path: str,
        tier: str = "free",
        budget_usd: float = 1.0,
        models: list[str] | None = None,
        max_per_provider: int = 5,
        judge: str | None = None,
        allow_unreviewed: bool = False,
    ) -> dict[str, Any]:
        """Run a (small) eval and wait for the result. Prefer start_eval for big runs."""
        return await svc().run_task(
            task_path,
            RunOptions(
                models=models,
                max_per_provider=max_per_provider,
                judge=judge,
                allow_unreviewed=allow_unreviewed,
                tiers=_tiers(tier),
                budget_usd=budget_usd,
            ),
        )

    @server.tool()
    async def generate_examples(
        task_path: str,
        mode: str = "draft",
        n: int = 20,
        teachers: list[str] | None = None,
        inputs: list[str] | None = None,
        focus: str = "",
    ) -> dict[str, Any]:
        """Add examples to a task file. mode: 'rules' (uses the task's gen spec + Python labeler,
        exact labels), 'draft' (teacher model writes inputs+expected), 'label' (teacher labels
        the given inputs). With 2+ teachers, disagreements are flagged. LLM-made examples are
        saved as unreviewed; ask the user to check them with review_examples."""
        return await svc().generate(task_path, mode, n=n, teachers=teachers, inputs=inputs, focus=focus)

    @server.tool()
    async def review_examples(task_path: str, limit: int = 10) -> dict[str, Any]:
        """Show unreviewed examples (teacher disagreements first) so the user can confirm them."""
        t = load_task(task_path)
        q = review_queue(t)[:limit]
        return {"unreviewed": len(t.unreviewed), "items": [e.to_dict() for e in q]}

    @server.tool()
    async def resolve_examples(
        task_path: str,
        accept: list[str] | None = None,
        reject: list[str] | None = None,
        corrections: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Apply the user's review: accept ids, reject (delete) ids, or set corrected expected
        values ({id: expected}); corrected examples are marked reviewed."""
        t = load_task(task_path)
        accept, reject, corrections = set(accept or []), set(reject or []), corrections or {}
        kept = []
        for e in t.examples:
            if e.id in reject:
                continue
            if e.id in corrections:
                e.expected, e.reviewed = corrections[e.id], True
                e.meta["corrected"] = True
            elif e.id in accept:
                e.reviewed = True
            kept.append(e)
        removed = len(t.examples) - len(kept)
        t.examples = kept
        t.save()
        return {"removed": removed, "unreviewed_left": len(t.unreviewed), "total": len(t.examples)}

    @server.tool()
    async def ask(picked_file: str, input: str) -> dict[str, Any]:
        """Send input through a picked chain (best model first, automatic fallback)."""
        fp = ModelPick.load(picked_file, config=svc().config, transport=svc().transport)
        try:
            text = await fp.acomplete(input)
        finally:
            await fp.aclose()
        return {"model": fp.last_ref, "output": text}

    @server.tool()
    async def read_report(task_name: str, out_dir: str = "modelpick-out") -> str:
        """Markdown report for a finished eval."""
        p = Path(out_dir) / task_name / "report.md"
        return p.read_text() if p.exists() else json.dumps({"error": f"{p} not found"})

    return server


def main(http: bool = False, host: str = "127.0.0.1", port: int = 8765) -> None:
    server = build_server()
    if http:
        server.run("streamable-http", host=host, port=port)
    else:
        server.run("stdio")
