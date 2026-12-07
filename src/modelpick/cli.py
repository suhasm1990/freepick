"""modelpick command line."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path

import yaml

from . import __version__
from .dataset import load_task
from .providers import load_config, mask, resolve_providers
from .report import export_env, export_litellm, leaderboard_text
from .scoring import Weights
from .service import EvalService, RunOptions, review_queue

EXAMPLES = {
    "ev": ["ev_charging.yaml", "ev_labeler.py"],
    "health-intent": ["health_intent.yaml"],
    "health-coach": ["health_coach.yaml"],
    "sql": ["text_to_sql.yaml", "sql_grader.py"],
}


def _print(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _service(args, quiet: bool = False) -> EvalService:
    cfg = load_config(args.config) if args.config else load_config()
    return EvalService(
        cfg,
        concurrency=getattr(args, "concurrency", 4),
        use_cache=not getattr(args, "no_cache", False),
        progress=None if quiet else _print,
    )


# ------------------------------------------------------------------ commands
def cmd_providers(args) -> int:
    provs = resolve_providers(load_config(args.config) if args.config else load_config())
    if not provs:
        _print(
            "No API keys found. Free tiers: OPENROUTER_API_KEY, NVIDIA_API_KEY, GROQ_API_KEY, GEMINI_API_KEY, "
            "CEREBRAS_API_KEY, MISTRAL_API_KEY. Paid: OPENAI_API_KEY, ANTHROPIC_API_KEY, DEEPSEEK_API_KEY "
            "(comma-separate multiple keys)."
        )
        return 1
    for p in provs:
        print(
            f"{p.name:<11} {p.spec.tier:<6} {len(p.keys)} key(s) {', '.join(mask(k) for k in p.keys):<30} "
            f"rpm/key={p.spec.rpm:<4} {p.spec.base_url}"
        )
    return 0


async def _discover(args) -> int:
    svc = _service(args, quiet=True)
    try:
        found, errors = await svc.discover(args.include, args.exclude, args.max_per_provider, _tiers(args))
    finally:
        await svc.aclose()
    if args.json:
        models = [{"ref": m.ref, "tier": m.tier, "price_per_1m": m.price} for m in found]
        print(json.dumps({"models": models, "errors": errors}, indent=2))
    else:
        for m in found:
            price = "" if m.tier == "free" else f"  ${m.price[0]:.2f} in / ${m.price[1]:.2f} out per 1M tokens"
            print(f"{m.ref:<60} {m.tier:<5}{price}")
        for p, e in errors.items():
            _print(f"! {p}: {e[:150]}")
        _print(f"{len(found)} chat models ({'/'.join(_tiers(args))})")
    return 0


def cmd_init(args) -> int:
    names = EXAMPLES[args.example] if args.example != "all" else sum(EXAMPLES.values(), [])
    dest = Path(args.dir)
    dest.mkdir(parents=True, exist_ok=True)
    pkg = resources.files("modelpick") / "examples"
    for n in dict.fromkeys(names):
        target = dest / n
        if target.exists() and not args.force:
            _print(f"skip {target} (exists; --force to overwrite)")
            continue
        target.write_text((pkg / n).read_text())
        _print(f"wrote {target}")
    return 0


async def _gen(args) -> int:
    svc = _service(args)
    inputs = None
    if args.inputs:
        from .gen import read_inputs

        inputs = read_inputs(args.inputs)
    try:
        res = await svc.generate(
            args.task,
            args.mode,
            n=args.n,
            teachers=args.teacher or None,
            inputs=inputs,
            focus=args.focus or "",
            seed=args.seed,
        )
    finally:
        await svc.aclose()
    print(
        json.dumps(res, indent=2, ensure_ascii=False)
        if args.json
        else f"Added {res['added']} examples to {res['file']} (total {res['total']}, "
        f"unreviewed {res['unreviewed']}, teacher disagreements {res['disagreements']})"
    )
    if res["unreviewed"]:
        _print(f"Next: modelpick review {args.task}")
    return 0


def _edit_value(value):
    """Edit a value in $EDITOR (YAML) or inline as JSON/text."""
    editor = os.environ.get("EDITOR")
    if editor:
        with tempfile.NamedTemporaryFile("w+", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(value, f, allow_unicode=True, sort_keys=False)
            name = f.name
        subprocess.call([*editor.split(), name])
        return yaml.safe_load(Path(name).read_text())
    raw = input("  new expected (JSON or plain text): ").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def cmd_review(args) -> int:
    task = load_task(args.task)
    queue = review_queue(task)
    if not queue:
        print("Nothing to review.")
        return 0
    print(
        f"{len(queue)} to review. [a]ccept  [e]dit expected  [r]eject  [s]kip  "
        f"[A]ccept all where teachers agreed  [q]uit"
    )
    for i, ex in enumerate(queue, 1):
        if ex.reviewed or ex not in task.examples:
            continue
        print("\n" + "─" * 70)
        flag = {False: "  ⚠ teachers DISAGREE", True: "  ✓ teachers agree"}.get(ex.meta.get("agreement"), "")
        print(f"[{i}/{len(queue)}] {ex.id}  ({ex.meta.get('source', '')}){flag}")
        print(f"INPUT:\n  {ex.input}")
        print(
            "EXPECTED:\n  "
            + yaml.safe_dump(ex.expected, allow_unicode=True, sort_keys=False).strip().replace("\n", "\n  ")
        )
        for t, lab in (ex.meta.get("second_opinions") or {}).items():
            print(f"  {t} says: {json.dumps(lab, ensure_ascii=False)}")
        while True:
            c = input("> ").strip()
            if c == "a":
                ex.reviewed = True
            elif c == "e":
                ex.expected, ex.reviewed = _edit_value(ex.expected), True
                ex.meta["corrected"] = True
            elif c == "r":
                task.examples.remove(ex)
            elif c == "A":
                n = 0
                for e in task.examples:
                    if not e.reviewed and e.meta.get("agreement") is True:
                        e.reviewed, n = True, n + 1
                print(f"  accepted {n}")
                if ex.reviewed:
                    break
                continue
            elif c == "q":
                task.save()
                print(f"Saved. {len(task.unreviewed)} left.")
                return 0
            elif c != "s":
                continue
            break
        task.save()
    print(f"\nDone. {len(task.unreviewed)} unreviewed left in {task.path}.")
    return 0


async def _run(args) -> int:
    svc = _service(args, quiet=args.json)
    opts = RunOptions(
        models=args.models.split(",") if args.models else None,
        include=args.include,
        exclude=args.exclude,
        max_per_provider=args.max_per_provider,
        judge=args.judge,
        probe=args.probe,
        weights=Weights.parse(args.weights),
        min_quality=args.min_quality,
        chain_size=args.chain_size,
        out_root=Path(args.out),
        allow_unreviewed=args.allow_unreviewed,
        tiers=_tiers(args),
        budget_usd=args.budget,
        optimize=args.optimize,
    )
    try:
        results = await svc.run_many(args.tasks, opts)
    finally:
        await svc.aclose()
    gate_failures = _gate(results, args.fail_under)
    if args.json:
        print(json.dumps({"results": results, "gate_failures": gate_failures}, indent=2))
        return 0 if all("error" not in r for r in results) and not gate_failures else 1
    code = 0
    for r in results:
        print("\n" + "═" * 80)
        if "error" in r:
            print(f"{r['task']}: ERROR {r['error']}")
            code = 1
            continue
        from .scoring import ModelScore

        scores = [ModelScore(**s) for s in r["leaderboard"]]
        print(f"{r['task']}  ·  {r['models_tested']} models tested")
        print(leaderboard_text(scores, top=10))
        print(f"\nBest: {r['best']}\nChain: {' → '.join(r['chain']) or 'none'}")
        if "paid" in r.get("tiers", []):
            bv = next((s for s in scores if s.ref == r.get("best_value")), None)
            if bv:
                print(f"Best value: {bv.ref} (${bv.cost_per_1k:.2f} per 1k calls, quality {bv.quality:.2f})")
            print(f"Spent this run: ${r.get('spent_usd', 0):.4f}")
        print(f"Files: {r['files']['report']}  {r['files']['picked']}")
    for msg in gate_failures:
        print(f"GATE FAILED: {msg}")
    return 1 if gate_failures else code


def _tiers(args) -> tuple[str, ...]:
    if getattr(args, "paid", False) and getattr(args, "free", False):
        return ("free", "paid")
    return ("paid",) if getattr(args, "paid", False) else ("free",)


def _gate(results: list[dict], fail_under: float | None) -> list[str]:
    if fail_under is None:
        return []
    failures = []
    for r in results:
        if "error" in r:
            failures.append(f"{r['task']}: {r['error']}")
            continue
        best = next((s for s in r["leaderboard"] if s["ref"] == r["best"]), None)
        quality = best["quality"] if best else 0.0
        if quality < fail_under:
            failures.append(f"{r['task']}: best quality {quality:.3f} < {fail_under}")
    return failures


def cmd_export(args) -> int:
    picked = yaml.safe_load(Path(args.picked).read_text())
    if args.format == "litellm":
        print(export_litellm(picked))
    elif args.format == "env":
        print(export_env(picked))
    else:
        print(json.dumps(picked, indent=2))
    return 0


def cmd_ask(args) -> int:
    from .client import ModelPick

    fp = ModelPick.load(args.picked, config=load_config(args.config) if args.config else None)
    text = fp.complete(args.input if args.input != "-" else sys.stdin.read())
    print(text)
    _print(f"(served by {fp.last_ref})")
    return 0


def cmd_mcp(args) -> int:
    from .mcp_server import main

    main(http=args.http, host=args.host, port=args.port)
    return 0


def cmd_serve(args) -> int:
    from .serve import main

    main(args.picked, host=args.host, port=args.port)
    return 0


# ------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="modelpick", description="Find the best LLM for YOUR task: free models by default, --paid with a budget."
    )
    p.add_argument("--version", action="version", version=f"modelpick {__version__}")
    p.add_argument("--config", help="path to modelpick.yaml (default: ./modelpick.yaml if present)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("providers", help="show providers with usable keys").set_defaults(fn=cmd_providers)

    d = sub.add_parser("discover", help="list free chat models your keys can reach")
    d.add_argument("--include")
    d.add_argument("--exclude")
    d.add_argument("--max-per-provider", type=int)
    d.add_argument("--free", action="store_true", help="free models (default)")
    d.add_argument("--paid", action="store_true", help="paid models; with --free, list both")
    d.add_argument("--json", action="store_true")
    d.set_defaults(afn=_discover)

    i = sub.add_parser("init", help="copy example task files")
    i.add_argument("example", nargs="?", default="all", choices=[*EXAMPLES, "all"])
    i.add_argument("--dir", default=".")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=cmd_init)

    g = sub.add_parser("gen", help="create examples: rules | draft | label")
    g.add_argument("task")
    g.add_argument("--mode", choices=["rules", "draft", "label"], default="draft")
    g.add_argument("-n", type=int, default=20)
    g.add_argument("--teacher", action="append", help="provider/model; repeat for cross-checking")
    g.add_argument("--inputs", help="real inputs to label (.txt, .jsonl, .csv)")
    g.add_argument("--focus", help="what the new examples should stress, e.g. 'ambiguous dates'")
    g.add_argument("--seed", type=int)
    g.add_argument("--json", action="store_true")
    g.set_defaults(afn=_gen)

    rv = sub.add_parser("review", help="approve, fix or reject generated examples")
    rv.add_argument("task")
    rv.set_defaults(fn=cmd_review)

    r = sub.add_parser("run", help="evaluate one or more tasks in parallel")
    r.add_argument("tasks", nargs="+")
    r.add_argument("--models", help="comma-separated provider/model refs (skip discovery)")
    r.add_argument("--include")
    r.add_argument("--exclude")
    r.add_argument("--max-per-provider", type=int, default=8)
    r.add_argument("--judge", help="provider/model for judge graders")
    r.add_argument("--probe", type=int, default=2, help="examples used to weed out dead models first")
    r.add_argument("--weights", default="0.7,0.2,0.1", help="quality,reliability,speed")
    r.add_argument("--min-quality", type=float, default=0.3, help="models below this never enter the chain")
    r.add_argument("--chain-size", type=int, default=3)
    r.add_argument("--concurrency", type=int, default=4, help="in-flight requests per provider")
    r.add_argument("--out", default="modelpick-out")
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--allow-unreviewed", action="store_true")
    r.add_argument("--json", action="store_true", help="machine-readable output for agents/CI")
    r.add_argument("--free", action="store_true", help="free models (default)")
    r.add_argument("--paid", action="store_true", help="paid models; with --free, compare both")
    r.add_argument("--budget", type=float, default=1.0, help="hard cap in USD on paid spend (default 1.00)")
    r.add_argument(
        "--optimize",
        choices=["quality", "value"],
        default="quality",
        help="value: put the cheapest model within 2 points of the best quality first",
    )
    r.add_argument(
        "--fail-under",
        type=float,
        help="exit 1 if the best model's quality is below this (CI gate for prompt/task changes)",
    )
    r.set_defaults(afn=_run)

    e = sub.add_parser("export", help="export a picked chain")
    e.add_argument("picked")
    e.add_argument("--format", choices=["litellm", "env", "json"], default="litellm")
    e.set_defaults(fn=cmd_export)

    a = sub.add_parser("ask", help="send one input through a picked chain")
    a.add_argument("picked")
    a.add_argument("input", help="text, or - for stdin")
    a.set_defaults(fn=cmd_ask)

    m = sub.add_parser("mcp", help="run the MCP server (stdio by default)")
    m.add_argument("--http", action="store_true")
    m.add_argument("--host", default="127.0.0.1")
    m.add_argument("--port", type=int, default=8765)
    m.set_defaults(fn=cmd_mcp)

    s = sub.add_parser("serve", help="OpenAI-compatible endpoint over picked chains")
    s.add_argument("picked", nargs="+")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=4141)
    s.set_defaults(fn=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if hasattr(args, "afn"):
            return asyncio.run(args.afn(args))
        return args.fn(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, FileNotFoundError) as e:
        _print(f"error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
