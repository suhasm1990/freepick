"""Runtime client: use the picked chain in your app, with fallback + cooldown."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from .discovery import ModelRef
from .graders import clean
from .llm import ProviderClient
from .providers import load_config, resolve_providers


class NoModelAvailable(RuntimeError):
    pass


class ModelPick:
    """Calls the best model for a task and falls back down the chain.

    pick = ModelPick.load("out/ev-charging/picked.yaml")
    text = pick.complete("Solar 4.2 kW, house 1.1 kW, car 38%, leave 07:30 ...")
    """

    def __init__(
        self,
        picked: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
        cooldown_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.picked = picked
        self.chain = [s["ref"] for s in picked.get("chain", [])]
        if not self.chain:
            raise NoModelAvailable("picked file has an empty chain; re-run `modelpick run`")
        self.system = picked.get("system", "")
        self.params = picked.get("params", {})
        self.cooldown_s = cooldown_s
        self._down_until: dict[str, float] = {}
        self._providers = {p.name: p for p in resolve_providers(config if config is not None else load_config())}
        self._transport = transport
        self._clients: dict[str, ProviderClient] = {}
        self.last_ref: str | None = None

    @classmethod
    def load(cls, path: str | Path, **kw: Any) -> ModelPick:
        return cls(yaml.safe_load(Path(path).read_text()), **kw)

    def _client(self, provider: str) -> ProviderClient | None:
        if provider not in self._clients:
            p = self._providers.get(provider)
            if p is None:
                return None
            self._clients[provider] = ProviderClient(p, transport=self._transport, max_retries=1)
        return self._clients[provider]

    async def achat(self, messages: list[dict[str, Any]], **params: Any) -> str:
        if self.system and not any(m.get("role") == "system" for m in messages):
            messages = [{"role": "system", "content": self.system}, *messages]
        merged = {**self.params, **params}
        errors = []
        now = time.monotonic()
        order = [r for r in self.chain if self._down_until.get(r, 0) <= now] or list(self.chain)
        for ref in order:
            m = ModelRef.parse(ref)
            client = self._client(m.provider)
            if client is None:
                errors.append(f"{ref}: no key for {m.provider}")
                continue
            res = await client.chat(m.model, messages, **merged)
            if res.ok:
                self.last_ref = ref
                return clean(res.text)
            errors.append(f"{ref}: {res.error}")
            self._down_until[ref] = time.monotonic() + self.cooldown_s
        raise NoModelAvailable("all models in chain failed: " + " | ".join(errors))

    async def acomplete(self, user_input: str, **params: Any) -> str:
        return await self.achat([{"role": "user", "content": user_input}], **params)

    def chat(self, messages: list[dict[str, Any]], **params: Any) -> str:
        return asyncio.run(self._once(self.achat(messages, **params)))

    def complete(self, user_input: str, **params: Any) -> str:
        return asyncio.run(self._once(self.acomplete(user_input, **params)))

    async def _once(self, coro):
        # sync helpers run a fresh event loop each time, so drop loop-bound clients afterwards
        try:
            return await coro
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self._clients.values()))
        self._clients.clear()
