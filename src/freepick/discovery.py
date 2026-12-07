"""Find the free chat models reachable with the user's keys."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

import httpx

from .llm import ProviderClient
from .providers import NON_CHAT, Provider


@dataclass(frozen=True)
class ModelRef:
    provider: str
    model: str

    @property
    def ref(self) -> str:
        return f"{self.provider}/{self.model}"

    @classmethod
    def parse(cls, ref: str) -> ModelRef:
        provider, _, model = ref.partition("/")
        if not model:
            raise ValueError(f"model ref must look like provider/model, got {ref!r}")
        return cls(provider, model)


async def discover(
    providers: list[Provider],
    *,
    include: str | None = None,
    exclude: str | None = None,
    max_per_provider: int | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[ModelRef], dict[str, str]]:
    """Return (free chat models, {provider: error}) across all providers."""
    inc = re.compile(include, re.I) if include else None
    exc = re.compile(exclude, re.I) if exclude else None
    errors: dict[str, str] = {}

    async def one(p: Provider) -> list[ModelRef]:
        client = ProviderClient(p, transport=transport, timeout=30)
        try:
            models = await client.list_models()
        except Exception as e:  # provider down or key bad: report, keep going
            errors[p.name] = f"{type(e).__name__}: {e}"
            return []
        finally:
            await client.aclose()
        refs = []
        for m in sorted(models, key=lambda m: m.get("id", "")):
            mid = m.get("id", "")
            if not mid or NON_CHAT.search(mid) or not p.spec.is_free(m):
                continue
            if inc and not inc.search(mid):
                continue
            if exc and exc.search(mid):
                continue
            refs.append(ModelRef(p.name, mid))
        return refs[:max_per_provider] if max_per_provider else refs

    results = await asyncio.gather(*(one(p) for p in providers))
    return [r for group in results for r in group], errors
