"""Make eval data easy to create.

Three ways in:
  rules   Random inputs from a field spec + your own Python labeler. Labels are
          exact, so examples come out pre-reviewed. Best for decision logic you
          can write down (EV charging, routing, thresholds).
  draft   A strong "teacher" model writes new inputs and expected outputs from
          your task description and a few seed examples. Optional extra teachers
          re-label each one; disagreements are flagged for review first.
  label   You bring real inputs (logs, chat history); teachers label them.

All LLM-made examples land with `reviewed: false`. `modelpick review` walks you
through them; `modelpick run` warns while any remain.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .dataset import Example, Task, example_id
from .graders import _load_callable, _values_match, extract_json

ChatFn = Callable[[str, list[dict[str, Any]]], Awaitable[str]]  # (ref, messages) -> text


# ----------------------------------------------------------------- rules mode
def _sample_field(spec: dict[str, Any], rng: random.Random) -> Any:
    if "choice" in spec:
        return rng.choice(spec["choice"])
    kind = spec.get("type", "float")
    if kind == "int":
        return rng.randint(int(spec["min"]), int(spec["max"]))
    if kind == "float":
        step = float(spec.get("step", 0.1))
        lo, hi = float(spec["min"]), float(spec["max"])
        steps = int(round((hi - lo) / step))
        return round(lo + rng.randint(0, steps) * step, 6)
    if kind == "bool":
        return rng.random() < float(spec.get("p_true", 0.5))
    if kind == "time":

        def mins(t: str) -> int:
            h, m = t.split(":")
            return int(h) * 60 + int(m)

        step = int(spec.get("step_min", 15))
        lo, hi = mins(spec.get("min", "00:00")), mins(spec.get("max", "23:59"))
        v = lo + rng.randint(0, (hi - lo) // step) * step
        return f"{v // 60:02d}:{v % 60:02d}"
    raise ValueError(f"unknown field type {kind!r}")


def gen_rules(task: Task, n: int, *, seed: int | None = None) -> list[Example]:
    cfg = task.extra.get("gen") or {}
    if not cfg.get("fields") or not cfg.get("template") or not cfg.get("label"):
        raise ValueError("rules mode needs gen.fields, gen.template and gen.label in the task file")
    base = task.path.parent if task.path else None
    label = _load_callable(cfg["label"], base)
    rng = random.Random(seed if seed is not None else cfg.get("seed"))
    existing = {e.input for e in task.examples}
    out: list[Example] = []

    def make(fields: dict[str, Any], tag: str) -> None:
        text = cfg["template"].format(**fields).strip()
        if text in existing:
            return
        expected = label(fields)
        if expected is None:  # labeler can veto impossible combos
            return
        existing.add(text)
        out.append(Example(id=example_id(text), input=text, expected=expected, meta={"source": tag, "fields": fields}))

    for case in cfg.get("edge_cases") or []:
        fields = {k: _sample_field(v, rng) for k, v in cfg["fields"].items()}
        fields.update(case)
        make(fields, "rules:edge")
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        make({k: _sample_field(v, rng) for k, v in cfg["fields"].items()}, "rules")
    return out[: max(n, len(cfg.get("edge_cases") or []))]


# ----------------------------------------------------------- teacher prompts
def _output_contract(task: Task) -> str:
    g = task.grader
    if g.get("type") == "json" or (
        g.get("type") == "all" and any(p.get("type") == "json" for p in g.get("graders", []))
    ):
        fields = g.get("fields") or next(
            (p.get("fields") for p in g.get("graders", []) if p.get("type") == "json"), None
        )
        return (
            "`expected` must be a JSON object"
            + (f" with keys {fields}" if fields else "")
            + ", exactly what a perfect answer would contain."
        )
    if g.get("type") == "judge":
        return "`expected` is a short description (1-2 sentences) of what a great answer must do for this input."
    if g.get("type") == "contains":
        return "`expected` is a list of short phrases a correct answer must contain."
    return "`expected` is the exact correct answer string."


def _seed_block(task: Task, k: int = 5) -> str:
    seeds = [e for e in task.examples if e.reviewed][:k]
    if not seeds:
        return "(no seed examples yet)"
    return json.dumps([{"input": e.input, "expected": e.expected} for e in seeds], indent=2, ensure_ascii=False)


DRAFT_PROMPT = """You are building an evaluation dataset for an LLM task.

TASK NAME: {name}
TASK DESCRIPTION: {description}
SYSTEM PROMPT THE MODEL UNDER TEST WILL GET:
\"\"\"{system}\"\"\"

{contract}

EXISTING EXAMPLES (match their style and format, do not repeat them):
{seeds}

{focus}Write {n} NEW examples. Cover the common cases, then deliberately include
tricky ones: boundary values, ambiguous wording, missing info, typos, and cases
where the obvious answer is wrong. Each input must be realistic and self-contained.

Reply with ONLY a JSON array: [{{"input": "...", "expected": ...}}, ...]"""

LABEL_PROMPT = """You are labeling data for an LLM evaluation.

TASK DESCRIPTION: {description}
SYSTEM PROMPT THE MODEL UNDER TEST WILL GET:
\"\"\"{system}\"\"\"

{contract}

LABELED EXAMPLES:
{seeds}

Label each input below. Reply with ONLY a JSON array of the expected values, in
the same order, one per input (no extra text):
{inputs}"""


async def _teacher_label(chat: ChatFn, teacher: str, task: Task, inputs: list[str]) -> list[Any]:
    prompt = LABEL_PROMPT.format(
        description=task.description or task.name,
        system=task.system,
        contract=_output_contract(task),
        seeds=_seed_block(task),
        inputs=json.dumps(inputs, indent=2, ensure_ascii=False),
    )
    text = await chat(teacher, [{"role": "user", "content": prompt}])
    labels = extract_json(text)
    if not isinstance(labels, list) or len(labels) != len(inputs):
        raise ValueError(
            f"{teacher} returned {len(labels) if isinstance(labels, list) else 'non-list'} labels for {len(inputs)} inputs"
        )
    return labels


def _agree(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and _values_match(a, b, 0.0)
    return _values_match(a, b, 0.0)


async def _cross_check(chat: ChatFn, task: Task, examples: list[Example], others: list[str], batch: int) -> None:
    for t in others:
        for i in range(0, len(examples), batch):
            chunk = examples[i : i + batch]
            try:
                labels = await _teacher_label(chat, t, task, [e.input for e in chunk])
            except Exception as e:
                for ex in chunk:
                    ex.meta.setdefault("check_errors", []).append(f"{t}: {e}")
                continue
            for ex, lab in zip(chunk, labels, strict=True):
                agrees = _agree(ex.expected, lab)
                ex.meta.setdefault("second_opinions", {})[t] = lab
                ex.meta["agreement"] = ex.meta.get("agreement", True) and agrees


async def gen_draft(
    chat: ChatFn,
    task: Task,
    n: int,
    teachers: list[str],
    *,
    focus: str = "",
    batch: int = 10,
) -> list[Example]:
    lead, others = teachers[0], teachers[1:]
    existing = {e.input for e in task.examples}
    out: list[Example] = []
    attempts = 0
    while len(out) < n and attempts < 4:
        attempts += 1
        want = min(batch, n - len(out))
        prompt = DRAFT_PROMPT.format(
            name=task.name,
            description=task.description or task.name,
            system=task.system,
            contract=_output_contract(task),
            seeds=_seed_block(task),
            focus=f"FOCUS ON: {focus}\n\n" if focus else "",
            n=want,
        )
        text = await chat(lead, [{"role": "user", "content": prompt}])
        try:
            items = extract_json(text)
        except ValueError:
            continue
        for it in items if isinstance(items, list) else []:
            inp = (it or {}).get("input")
            if not isinstance(inp, str) or not inp.strip() or inp in existing:
                continue
            existing.add(inp)
            out.append(
                Example(
                    id=example_id(inp),
                    input=inp.strip(),
                    expected=it.get("expected"),
                    reviewed=False,
                    meta={"source": f"draft:{lead}"},
                )
            )
    out = out[:n]
    if others:
        await _cross_check(chat, task, out, others, batch)
    return out


async def gen_label(
    chat: ChatFn, task: Task, inputs: list[str], teachers: list[str], *, batch: int = 10
) -> list[Example]:
    lead, others = teachers[0], teachers[1:]
    existing = {e.input for e in task.examples}
    inputs = [i for i in dict.fromkeys(x.strip() for x in inputs) if i and i not in existing]
    out: list[Example] = []
    for i in range(0, len(inputs), batch):
        chunk = inputs[i : i + batch]
        labels = await _teacher_label(chat, lead, task, chunk)
        out += [
            Example(id=example_id(x), input=x, expected=y, reviewed=False, meta={"source": f"label:{lead}"})
            for x, y in zip(chunk, labels, strict=True)
        ]
    if others:
        await _cross_check(chat, task, out, others, batch)
    return out


def read_inputs(path: str | Path) -> list[str]:
    """Inputs from .txt (one per line, or blocks split by a line of ---), .jsonl ({"input"}), .csv (input column)."""
    p = Path(path)
    text = p.read_text()
    if p.suffix == ".jsonl":
        return [json.loads(line)["input"] for line in text.splitlines() if line.strip()]
    if p.suffix == ".csv":
        import csv

        return [row["input"] for row in csv.DictReader(text.splitlines())]
    if re.search(r"^---\s*$", text, re.M):
        return [b.strip() for b in re.split(r"^---\s*$", text, flags=re.M) if b.strip()]
    return [line.strip() for line in text.splitlines() if line.strip()]
