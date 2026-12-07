"""Task files: a system prompt, call params, a grader and examples."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Example:
    id: str
    input: str | None = None
    messages: list[dict[str, Any]] | None = None
    expected: Any = None
    grader: dict[str, Any] | None = None  # per-example override
    reviewed: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id}
        if self.messages is not None:
            d["messages"] = self.messages
        else:
            d["input"] = self.input
        d["expected"] = self.expected
        if self.grader:
            d["grader"] = self.grader
        if not self.reviewed:
            d["reviewed"] = False
        if self.meta:
            d["meta"] = self.meta
        return d


@dataclass
class Task:
    name: str
    system: str = ""
    params: dict[str, Any] = field(default_factory=lambda: {"temperature": 0, "max_tokens": 512})
    grader: dict[str, Any] = field(default_factory=lambda: {"type": "exact"})
    pass_threshold: float = 1.0
    description: str = ""
    examples: list[Example] = field(default_factory=list)
    path: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. gen settings, kept on save

    def messages_for(self, ex: Example) -> list[dict[str, Any]]:
        if ex.messages is not None:
            msgs = list(ex.messages)
            if self.system and not any(m.get("role") == "system" for m in msgs):
                msgs.insert(0, {"role": "system", "content": self.system})
            return msgs
        msgs = [{"role": "system", "content": self.system}] if self.system else []
        msgs.append({"role": "user", "content": ex.input or ""})
        return msgs

    def grader_for(self, ex: Example) -> dict[str, Any]:
        return ex.grader or self.grader

    @property
    def unreviewed(self) -> list[Example]:
        return [e for e in self.examples if not e.reviewed]

    def fingerprint(self) -> str:
        blob = json.dumps(
            {
                "system": self.system,
                "params": self.params,
                "grader": self.grader,
                "examples": [e.to_dict() for e in self.examples],
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.description:
            d["description"] = self.description
        d["system"] = self.system
        d["params"] = self.params
        d["grader"] = self.grader
        d["pass_threshold"] = self.pass_threshold
        d.update(self.extra)
        d["examples"] = [e.to_dict() for e in self.examples]
        return d

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path or self.path or f"{self.name}.yaml")
        p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True, width=100))
        self.path = p
        return p


_KNOWN = {"name", "description", "system", "params", "grader", "pass_threshold", "examples"}


def example_id(payload: Any) -> str:
    return "ex-" + hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:8]


def parse_example(raw: dict[str, Any]) -> Example:
    if "input" not in raw and "messages" not in raw:
        raise ValueError(f"example needs 'input' or 'messages': {raw}")
    return Example(
        id=str(raw.get("id") or example_id(raw.get("messages") or raw.get("input"))),
        input=raw.get("input"),
        messages=raw.get("messages"),
        expected=raw.get("expected"),
        grader=raw.get("grader"),
        reviewed=bool(raw.get("reviewed", True)),
        meta=raw.get("meta") or {},
    )


def load_task(path: str | Path) -> Task:
    p = Path(path)
    if p.suffix == ".jsonl":
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        return Task(name=p.stem, examples=[parse_example(r) for r in rows], path=p)
    raw = yaml.safe_load(p.read_text()) or {}
    task = Task(
        name=raw.get("name") or p.stem,
        description=raw.get("description", ""),
        system=raw.get("system", ""),
        params=raw.get("params") or {"temperature": 0, "max_tokens": 512},
        grader=raw.get("grader") or {"type": "exact"},
        pass_threshold=float(raw.get("pass_threshold", 1.0)),
        examples=[parse_example(e) for e in raw.get("examples") or []],
        path=p,
        extra={k: v for k, v in raw.items() if k not in _KNOWN},
    )
    ids = [e.id for e in task.examples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{p}: duplicate example ids")
    return task
