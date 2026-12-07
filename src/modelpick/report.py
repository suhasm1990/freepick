"""Write results.json, report.md, picked.yaml and router exports."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import yaml

from .dataset import Task
from .providers import Provider
from .runner import ModelRun
from .scoring import ModelScore


def leaderboard_md(scores: list[ModelScore], top: int | None = None) -> str:
    rows = scores[:top] if top else scores
    head = (
        "| # | model | tier | score | quality | pass | reliab. | 429s | p50 s | p95 s | $/1k calls | note |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for i, s in enumerate(rows, 1):
        mark = "" if s.eligible else " ✗"
        lines.append(
            f"| {i} | `{s.ref}`{mark} | {s.tier} | {s.composite:.3f} | {s.quality:.2f} | {s.pass_rate:.0%} | "
            f"{s.reliability:.0%} | {s.rate_limit_hits} | {s.p50_latency:.2f} | {s.p95_latency:.2f} | "
            f"{s.cost_per_1k:.2f} | {s.note[:60]} |"
        )
    return head + "\n".join(lines)


def leaderboard_text(scores: list[ModelScore], top: int = 15) -> str:
    out = [
        f"{'#':>2}  {'model':<46} {'tier':<5} {'score':>6} {'qual':>5} {'pass':>5} {'rel':>4} {'p50s':>5} {'$/1k':>7}"
    ]
    for i, s in enumerate(scores[:top], 1):
        name = s.ref if len(s.ref) <= 45 else s.ref[:44] + "…"
        flag = " " if s.eligible else "✗"
        out.append(
            f"{i:>2}{flag} {name:<46} {s.tier:<5} {s.composite:>6.3f} {s.quality:>5.2f} "
            f"{s.pass_rate:>5.0%} {s.reliability:>4.0%} {s.p50_latency:>5.1f} {s.cost_per_1k:>7.2f}"
        )
    return "\n".join(out)


def write_outputs(
    out_dir: Path,
    task: Task,
    runs: list[ModelRun],
    scores: list[ModelScore],
    chain: list[ModelScore],
    providers: list[Provider],
    meta: dict[str, Any],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    pmap = {p.name: p for p in providers}

    results = {
        "task": task.name,
        "task_fingerprint": task.fingerprint(),
        "generated_at": now,
        **meta,
        "leaderboard": [s.to_dict() for s in scores],
        "runs": [r.to_dict() for r in runs],
    }
    paths = {"results": out_dir / "results.json", "report": out_dir / "report.md", "picked": out_dir / "picked.yaml"}
    paths["results"].write_text(json.dumps(results, indent=2))

    # Per-example failures for the winner help users fix prompts or labels.
    winner_misses = ""
    if chain:
        run = next(r for r in runs if r.ref == chain[0].ref)
        misses = [r for r in run.results if r.score < task.pass_threshold][:10]
        if misses:
            winner_misses = "\n\n## Where the top model missed\n\n" + "\n".join(
                f"- `{m.example_id}` score {m.score:.2f}: {m.error or m.reason or 'low score'}" for m in misses
            )
    md = (
        f"# modelpick report: {task.name}\n\n"
        f"Generated {now} · {len(task.examples)} examples · {len(runs)} models · task `{task.fingerprint()}`\n\n"
        f"**Fallback chain:** "
        + (" → ".join(f"`{c.ref}`" for c in chain) or "none (no eligible model)")
        + (
            f"\n\n**Best value:** `{meta['best_value']}` · **Spent this run:** ${meta.get('spent_usd', 0):.4f}"
            if "paid" in meta.get("tiers", []) and meta.get("best_value")
            else ""
        )
        + "\n\n## Leaderboard\n\n"
        + leaderboard_md(scores)
        + "\n\nScore = weighted quality, reliability (minus a rate-limit penalty) and relative speed. "
        "✗ = unavailable or below thresholds." + winner_misses + "\n"
    )
    paths["report"].write_text(md)

    picked = {
        "modelpick": 1,
        "task": task.name,
        "task_fingerprint": task.fingerprint(),
        "generated_at": now,
        "system": task.system,
        "params": task.params,
        "chain": [
            {
                "ref": c.ref,
                "provider": c.provider,
                "model": c.ref.split("/", 1)[1],
                "base_url": pmap[c.provider].spec.base_url if c.provider in pmap else None,
                "key_env": pmap[c.provider].key_env if c.provider in pmap else None,
                "tier": c.tier,
                "cost_per_1k_calls_usd": round(c.cost_per_1k, 4),
                "quality": round(c.quality, 3),
                "pass_rate": round(c.pass_rate, 3),
                "p50_latency": round(c.p50_latency, 2),
            }
            for c in chain
        ],
    }
    paths["picked"].write_text(yaml.safe_dump(picked, sort_keys=False, allow_unicode=True, width=100))
    return paths


def export_litellm(picked: dict[str, Any]) -> str:
    """LiteLLM proxy config: one deployment per chain step, wired as ordered fallbacks."""
    name = picked["task"]
    model_list, names = [], []
    for i, step in enumerate(picked["chain"], 1):
        alias = f"{name}-{i}"
        names.append(alias)
        params: dict[str, Any] = {"model": f"openai/{step['model']}", "api_base": step["base_url"]}
        if step.get("key_env"):
            params["api_key"] = f"os.environ/{step['key_env']}"
        model_list.append({"model_name": alias, "litellm_params": params})
    cfg = {
        "model_list": model_list,
        "router_settings": {"fallbacks": [{names[0]: names[1:]}] if len(names) > 1 else []},
    }
    return yaml.safe_dump(cfg, sort_keys=False)


def export_env(picked: dict[str, Any]) -> str:
    first = picked["chain"][0]
    lines = [
        f"OPENAI_BASE_URL={first['base_url']}",
        f"MODELPICK_MODEL={first['model']}",
        f"MODELPICK_CHAIN={','.join(s['ref'] for s in picked['chain'])}",
    ]
    if first.get("key_env"):
        lines.append(f"# OPENAI_API_KEY=${{{first['key_env']}}}")
    return "\n".join(lines)
