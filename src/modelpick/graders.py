"""Graders turn (model output, example) into a score in [0, 1].

Types: exact, contains, regex, json, python, judge, all (weighted mix).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
import string
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dataset import Example

JudgeFn = Callable[[list[dict[str, Any]]], Awaitable[str]]


@dataclass
class Grade:
    score: float
    reason: str = ""


GraderFn = Callable[["GradeContext", dict, str, Example], Awaitable[Grade]]
_REGISTRY: dict[str, GraderFn] = {}
_PLUGINS_LOADED = False


def register_grader(name: str) -> Callable[[GraderFn], GraderFn]:
    """Register a grader type usable as `grader: {type: <name>}` in task files.

        @register_grader("word_limit")
        async def word_limit(ctx, cfg, output, example):
            ok = len(output.split()) <= cfg.get("max", 100)
            return Grade(1.0 if ok else 0.0)

    Third-party packages can expose graders through the `modelpick.graders`
    entry-point group (value: an importable function decorated like above).
    """

    def deco(fn: GraderFn) -> GraderFn:
        _REGISTRY[name] = fn
        return fn

    return deco


def _load_plugins() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    _PLUGINS_LOADED = True
    from importlib.metadata import entry_points

    for ep in entry_points(group="modelpick.graders"):
        fn = ep.load()
        _REGISTRY.setdefault(ep.name, fn)


def grader_types() -> list[str]:
    _load_plugins()
    return sorted(_REGISTRY)


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```\s*$", re.S)


def clean(text: str) -> str:
    """Drop reasoning blocks and wrapping code fences that many free models emit."""
    text = _THINK.sub("", text or "").strip()
    m = _FENCE.match(text)
    return m.group(1).strip() if m else text


def _norm(s: Any) -> str:
    s = str(s).lower().strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def extract_json(text: str) -> Any:
    text = clean(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # fall back to the first balanced {...} or [...] block
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    esc = (ch == "\\") and not esc
                    if ch == '"' and not esc:
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start : i + 1])
                        except json.JSONDecodeError:
                            break
            start = text.find(opener, start + 1)
    raise ValueError("no JSON object found")


def _values_match(exp: Any, got: Any, tol: float | None) -> bool:
    if isinstance(exp, (int, float)) and not isinstance(exp, bool) and isinstance(got, (int, float)):
        return abs(float(exp) - float(got)) <= (tol or 0)
    if isinstance(exp, str) and isinstance(got, str):
        return _norm(exp) == _norm(got)
    if isinstance(exp, list) and isinstance(got, list):
        return sorted(map(_norm, exp)) == sorted(map(_norm, got))
    if isinstance(exp, dict) and isinstance(got, dict):
        return all(k in got and _values_match(v, got[k], tol) for k, v in exp.items())
    return exp == got


def _load_callable(spec: str, base: Path | None) -> Callable[..., Any]:
    target, _, fn = spec.rpartition(":")
    if not target:
        raise ValueError(f"python grader needs 'module:function' or 'file.py:function', got {spec!r}")
    if target.endswith(".py"):
        path = Path(target)
        if not path.is_absolute() and base is not None:
            path = base / path
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    return getattr(mod, fn)


JUDGE_PROMPT = """You are grading an AI assistant's answer.

RUBRIC:
{rubric}

TASK INPUT:
{input}

REFERENCE (may be a description of a good answer, or empty):
{expected}

ASSISTANT ANSWER:
{output}

Score the answer from 0 to 10 against the rubric. Reply with ONLY JSON:
{{"score": <0-10>, "reason": "<one sentence>"}}"""


@dataclass
class GradeContext:
    base_dir: Path | None = None
    judge: JudgeFn | None = None
    fn_cache: dict[str, Callable[..., Any]] | None = None

    async def grade(self, cfg: dict[str, Any], output: str, ex: Example) -> Grade:
        return await grade(self, cfg, output, ex)


async def grade(ctx: GradeContext, cfg: dict[str, Any], output: str, ex: Example) -> Grade:
    _load_plugins()
    kind = cfg.get("type", "exact")
    fn = _REGISTRY.get(kind)
    if fn is None:
        raise ValueError(f"unknown grader type {kind!r}; available: {grader_types()}")
    try:
        return await fn(ctx, cfg, output, ex)
    except Exception as e:
        return Grade(0.0, f"grader error: {e}")


class Grader(GradeContext):
    """Back-compat constructor used by the runner."""

    def __init__(self, base_dir: Path | None = None, judge: JudgeFn | None = None) -> None:
        super().__init__(base_dir=base_dir, judge=judge, fn_cache={})


@register_grader("exact")
async def _g_exact(ctx, cfg, output, ex):
    ok = _norm(clean(output)) == _norm(ex.expected)
    return Grade(1.0 if ok else 0.0, "" if ok else f"expected {ex.expected!r}")


@register_grader("contains")
async def _g_contains(ctx, cfg, output, ex):
    needles = ex.expected if isinstance(ex.expected, list) else [ex.expected]
    hay = _norm(clean(output))
    hits = [n for n in needles if _norm(n) in hay]
    if cfg.get("mode", "all") == "any":
        return Grade(1.0 if hits else 0.0)
    missing = [n for n in needles if n not in hits]
    return Grade(len(hits) / len(needles), f"missing {missing}" if missing else "")


@register_grader("regex")
async def _g_regex(ctx, cfg, output, ex):
    pattern = cfg.get("pattern") or ex.expected
    ok = re.search(pattern, clean(output), re.I | re.S) is not None
    return Grade(1.0 if ok else 0.0)


@register_grader("json")
async def _g_json(ctx, cfg, output, ex):
    try:
        got = extract_json(output)
    except ValueError:
        return Grade(0.0, "invalid JSON")
    if cfg.get("schema"):
        try:
            import jsonschema
        except ImportError as e:
            raise RuntimeError("install modelpick[schema] for JSON schema checks") from e
        try:
            jsonschema.validate(got, cfg["schema"])
        except jsonschema.ValidationError as e:
            return Grade(0.0, f"schema: {e.message}")
    exp = ex.expected
    if not isinstance(exp, dict):
        return Grade(1.0 if exp is None or _values_match(exp, got, None) else 0.0)
    if not isinstance(got, dict):
        return Grade(0.0, "expected a JSON object")
    fields = cfg.get("fields") or list(exp.keys())
    tolerance: dict[str, float] = cfg.get("tolerance") or {}
    weights: dict[str, float] = cfg.get("weights") or {}
    total = sum(weights.get(f, 1.0) for f in fields)
    earned, misses = 0.0, []
    for f in fields:
        if f in got and _values_match(exp.get(f), got[f], tolerance.get(f)):
            earned += weights.get(f, 1.0)
        else:
            misses.append(f"{f}: want {exp.get(f)!r} got {got.get(f)!r}")
    return Grade(earned / total if total else 1.0, "; ".join(misses))


@register_grader("python")
async def _g_python(ctx, cfg, output, ex):
    spec = cfg["fn"]
    cache = ctx.fn_cache if ctx.fn_cache is not None else {}
    if spec not in cache:
        cache[spec] = _load_callable(spec, ctx.base_dir)
    res = cache[spec](clean(output), ex)
    if hasattr(res, "__await__"):
        res = await res
    if isinstance(res, tuple):
        return Grade(float(res[0]), str(res[1]))
    return Grade(float(res))


@register_grader("judge")
async def _g_judge(ctx, cfg, output, ex):
    if ctx.judge is None:
        raise RuntimeError("judge grader needs a judge model (task `judge:` or --judge provider/model)")
    user_input = ex.input if ex.input is not None else json.dumps(ex.messages)
    prompt = JUDGE_PROMPT.format(
        rubric=cfg.get("rubric", "Is the answer correct, helpful and well grounded?"),
        input=user_input,
        expected=json.dumps(ex.expected, ensure_ascii=False) if ex.expected is not None else "",
        output=clean(output),
    )
    reply = await ctx.judge([{"role": "user", "content": prompt}])
    data = extract_json(reply)
    score = max(0.0, min(10.0, float(data["score"]))) / 10.0
    return Grade(score, str(data.get("reason", "")))


@register_grader("max_words")
async def _g_max_words(ctx, cfg, output, ex):
    n = len(clean(output).split())
    limit = int(cfg.get("max", 150))
    return Grade(1.0 if n <= limit else 0.0, "" if n <= limit else f"{n} words > {limit}")


@register_grader("all")
async def _g_all(ctx, cfg, output, ex):
    parts = cfg.get("graders") or []
    if not parts:
        return Grade(0.0, "no graders listed")
    total_w, acc, reasons = 0.0, 0.0, []
    for part in parts:
        w = float(part.get("weight", 1.0))
        g = await grade(ctx, part, output, ex)
        if g.reason:
            reasons.append(f"[{part.get('type')}] {g.reason}")
        if part.get("gate") and g.score < 1.0:  # hard requirement failed
            return Grade(0.0, "; ".join(reasons))
        acc += w * g.score
        total_w += w
    return Grade(acc / total_w if total_w else 0.0, "; ".join(reasons))
