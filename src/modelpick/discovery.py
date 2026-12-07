"""Find the chat models reachable with the user's keys, by tier (free / paid)."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

import httpx

from .llm import ProviderClient
from .pricing import Price, price_from_openrouter_entry
from .providers import NON_CHAT, Provider

TIERS = ("free", "paid")


@dataclass(frozen=True)
class ModelRef:
    provider: str
    model: str
    tier: str = field(default="free", compare=False)
    price: Price | None = field(default=None, compare=False)  # $/1M tokens (in, out); None = unknown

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
    tiers: tuple[str, ...] = ("free",),
    include: str | None = None,
    exclude: str | None = None,
    max_per_provider: int | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[ModelRef], dict[str, str]]:
    """Return (chat models in the requested tiers, {provider: error})."""
    inc = re.compile(include, re.I) if include else None
    exc = re.compile(exclude, re.I) if exclude else None
    errors: dict[str, str] = {}

    async def one(p: Provider) -> list[ModelRef]:
        if p.spec.tier != "mixed" and p.spec.tier not in tiers:
            return []  # don't even call /models on providers that can't match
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
            if not mid or NON_CHAT.search(mid):
                continue
            tier = p.spec.model_tier(m)
            if tier not in tiers:
                continue
            if inc and not inc.search(mid):
                continue
            if exc and exc.search(mid):
                continue
            price: Price | None = (0.0, 0.0) if tier == "free" else p.spec.prices.get(mid)
            if price is None and p.spec.tier == "mixed":
                price = price_from_openrouter_entry(m)
            refs.append(ModelRef(p.name, mid, tier, price))
        if not max_per_provider:
            return refs
        return [r for t in TIERS for r in [x for x in refs if x.tier == t][:max_per_provider]]

    results = await asyncio.gather(*(one(p) for p in providers))
    return [r for group in results for r in group], errors
