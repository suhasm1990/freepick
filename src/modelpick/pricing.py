"""Model prices, spend tracking and the budget guard for --paid runs.

Prices are USD per 1M tokens (input, output). Sources, in priority order:
  1. `prices:` in modelpick.yaml (or a custom provider's `prices:`)
  2. pricing returned by the provider's /models (OpenRouter does this)
  3. OpenRouter's public catalog, matched by model name (covers OpenAI,
     Anthropic, DeepSeek, Mistral, Google and many open models)
A paid model with no known price is skipped, so a run can never spend
money it can't account for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import httpx

CATALOG_URL = "https://openrouter.ai/api/v1/models"
VENDOR = {
    "openai": "openai",
    "anthropic": "anthropic",
    "deepseek": "deepseek",
    "mistral": "mistralai",
    "gemini": "google",
}

Price = tuple[float, float]


def _norm_model(name: str) -> str:
    name = name.lower().split("/")[-1].removesuffix(":free")
    name = re.sub(r"-\d{8}$|-\d{4}-\d{2}-\d{2}$|-latest$", "", name)  # date / latest suffixes
    return name.replace(".", "-")


def price_from_openrouter_entry(entry: dict[str, Any]) -> Price | None:
    p = entry.get("pricing") or {}
    try:
        return float(p["prompt"]) * 1e6, float(p["completion"]) * 1e6
    except (KeyError, TypeError, ValueError):
        return None


@dataclass
class Catalog:
    by_id: dict[str, Price] = field(default_factory=dict)  # "openai/gpt-x" -> price
    by_name: dict[str, list[tuple[str, Price]]] = field(default_factory=dict)

    @classmethod
    def from_entries(cls, entries: list[dict[str, Any]]) -> Catalog:
        cat = cls()
        for e in entries:
            pr = price_from_openrouter_entry(e)
            if pr is None or e.get("id", "").endswith(":free"):
                continue
            cat.by_id[e["id"]] = pr
            cat.by_name.setdefault(_norm_model(e["id"]), []).append((e["id"], pr))
        return cat

    def lookup(self, provider: str, model: str) -> Price | None:
        vendor = VENDOR.get(provider)
        if vendor and (hit := self.by_id.get(f"{vendor}/{model}")):
            return hit
        matches = self.by_name.get(_norm_model(model), [])
        if vendor:
            preferred = [pr for mid, pr in matches if mid.startswith(vendor + "/")]
            if preferred:
                return preferred[0]
        return matches[0][1] if len(matches) == 1 else None


async def fetch_catalog(transport: httpx.AsyncBaseTransport | None = None) -> Catalog:
    try:
        async with httpx.AsyncClient(timeout=20, transport=transport) as c:
            r = await c.get(CATALOG_URL)
            r.raise_for_status()
            return Catalog.from_entries(r.json().get("data", []))
    except Exception:
        return Catalog()  # offline or blocked: config prices still work


@dataclass
class PriceBook:
    """ref -> (tier, price). Filled by discovery; consulted by the runner."""

    entries: dict[str, tuple[str, Price | None]] = field(default_factory=dict)

    def set(self, ref: str, tier: str, price: Price | None) -> None:
        self.entries[ref] = (tier, price)

    def tier(self, ref: str) -> str:
        return self.entries.get(ref, ("free", None))[0]

    def price(self, ref: str) -> Price | None:
        tier, price = self.entries.get(ref, ("free", None))
        return (0.0, 0.0) if tier == "free" else price

    def cost(self, ref: str, usage: dict[str, Any], fallback_in: int = 0, fallback_out: int = 0) -> float:
        price = self.price(ref)
        if not price:
            return 0.0
        tin = usage.get("prompt_tokens") or fallback_in
        tout = usage.get("completion_tokens") or fallback_out
        return (tin * price[0] + tout * price[1]) / 1e6


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    """Hard spend cap. Each paid call reserves its worst case (prompt + max_tokens)
    before it is sent, so concurrent calls can never push spend past the limit."""

    limit_usd: float
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    refused: int = 0

    @property
    def exhausted(self) -> bool:
        return self.spent_usd >= self.limit_usd

    def try_reserve(self, usd: float) -> bool:
        if self.spent_usd + self.reserved_usd + usd > self.limit_usd:
            self.refused += 1
            return False
        self.reserved_usd += usd
        return True

    def release(self, usd: float) -> None:
        self.reserved_usd = max(0.0, self.reserved_usd - usd)

    def add(self, usd: float) -> None:
        self.spent_usd += usd


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)
