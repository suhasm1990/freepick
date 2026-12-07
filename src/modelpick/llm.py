"""Async OpenAI-compatible client with key rotation, pacing and retries."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .providers import Provider


@dataclass
class CallResult:
    ok: bool
    text: str = ""
    latency_s: float = 0.0
    status: int | None = None
    error: str = ""
    rate_limited: int = 0  # number of 429s hit while serving this call
    attempts: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0


class ProviderClient:
    """One client per provider. Paces requests per key and rotates keys on 429."""

    def __init__(
        self,
        provider: Provider,
        *,
        timeout: float = 60.0,
        max_retries: int = 3,
        concurrency: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.provider = provider
        self.spec = provider.spec
        self.max_retries = max_retries
        self._sem = asyncio.Semaphore(concurrency)
        self._key_idx = 0
        self._dead_keys: set[int] = set()
        self._next_slot = [0.0] * len(provider.keys)  # per-key earliest send time
        self._interval = 60.0 / max(self.spec.rpm, 1)
        self._lock = asyncio.Lock()
        self._client = httpx.AsyncClient(
            base_url=self.spec.base_url,
            timeout=timeout,
            transport=transport,
            headers={"Content-Type": "application/json", **self.spec.headers},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    # ---- key + pacing -------------------------------------------------
    async def _acquire_key(self) -> int:
        async with self._lock:
            live = [i for i in range(len(self.provider.keys)) if i not in self._dead_keys]
            if not live:
                raise RuntimeError(f"{self.provider.name}: all API keys rejected")
            # pick the live key that frees up soonest
            idx = min(live, key=lambda i: self._next_slot[i])
            now = time.monotonic()
            wait = max(0.0, self._next_slot[idx] - now)
            self._next_slot[idx] = max(now, self._next_slot[idx]) + self._interval
        if wait:
            await asyncio.sleep(wait)
        return idx

    def _penalize(self, idx: int, seconds: float) -> None:
        self._next_slot[idx] = max(self._next_slot[idx], time.monotonic() + seconds)

    def _headers(self, idx: int) -> dict[str, str]:
        key = self.provider.keys[idx]
        if not key or key.lower() == "none":
            return {}
        return {"Authorization": f"Bearer {key}", **{h: key for h in self.spec.key_headers}}

    # ---- API ----------------------------------------------------------
    async def list_models(self) -> list[dict[str, Any]]:
        idx = await self._acquire_key()
        r = await self._client.get("/models", headers=self._headers(idx))
        r.raise_for_status()
        body = r.json()
        data = body.get("data", body if isinstance(body, list) else [])
        prefix = self.spec.strip_model_prefix
        for m in data:
            if prefix and m.get("id", "").startswith(prefix):
                m["id"] = m["id"][len(prefix) :]
        return data

    async def chat(self, model: str, messages: list[dict[str, Any]], **params: Any) -> CallResult:
        payload = {"model": model, "messages": messages, **params}
        res = CallResult(ok=False)
        async with self._sem:
            for attempt in range(1, self.max_retries + 2):
                res.attempts = attempt
                try:
                    idx = await self._acquire_key()
                except RuntimeError as e:
                    res.error = str(e)
                    return res
                t0 = time.monotonic()
                try:
                    r = await self._client.post("/chat/completions", json=payload, headers=self._headers(idx))
                except (httpx.TimeoutException, httpx.TransportError) as e:
                    res.error, res.status = f"{type(e).__name__}: {e}", None
                    await asyncio.sleep(min(2**attempt, 10))
                    continue
                res.latency_s = time.monotonic() - t0
                res.status = r.status_code
                if r.status_code == 200:
                    try:
                        body = r.json()
                        choice = (body.get("choices") or [{}])[0]
                        content = (choice.get("message") or {}).get("content")
                        if content is None:
                            raise ValueError("empty content")
                        res.ok, res.text, res.usage = True, content, body.get("usage") or {}
                        res.error = ""
                        return res
                    except Exception as e:  # malformed body counts as failure, no retry
                        res.error = f"bad response: {e}"
                        return res
                if r.status_code == 429:
                    res.rate_limited += 1
                    retry_after = _retry_after(r)
                    self._penalize(idx, retry_after)
                    res.error = "rate limited (429)"
                    if len(self.provider.keys) - len(self._dead_keys) <= 1:
                        await asyncio.sleep(min(retry_after, 30))
                    continue
                if r.status_code in (401, 403):
                    self._dead_keys.add(idx)
                    res.error = f"auth error {r.status_code}"
                    continue
                if r.status_code >= 500:
                    res.error = f"server error {r.status_code}"
                    await asyncio.sleep(min(2**attempt + random.random(), 15))
                    continue
                # other 4xx: model gone, bad params, context too long... not retryable
                res.error = f"{r.status_code}: {r.text[:200]}"
                return res
        return res


def _retry_after(r: httpx.Response) -> float:
    val = r.headers.get("retry-after")
    try:
        return max(0.0, float(val)) if val else 5.0
    except ValueError:
        return 5.0
