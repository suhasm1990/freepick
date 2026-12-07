"""Turn raw runs into a ranked leaderboard and a fallback chain."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any

from .runner import ModelRun

SPEED_BASELINE_S = 0.5


@dataclass
class Weights:
    quality: float = 0.7
    reliability: float = 0.2
    speed: float = 0.1

    @classmethod
    def parse(cls, s: str) -> Weights:
        q, r, sp = (float(x) for x in s.split(","))
        return cls(q, r, sp)


@dataclass
class ModelScore:
    ref: str
    provider: str
    status: str
    n: int
    quality: float  # mean grade, failed calls count as 0
    pass_rate: float  # share of examples scoring >= pass_threshold
    reliability: float  # share of calls that returned (after retries)
    rate_limit_hits: int
    p50_latency: float
    p95_latency: float
    speed: float = 0.0
    composite: float = 0.0
    eligible: bool = True
    note: str = ""
    tier: str = "free"
    cost_per_1k: float = 0.0  # USD per 1,000 calls at this task's typical size
    spent_usd: float = 0.0  # real spend in this run (cache hits cost nothing)

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def score_runs(
    runs: list[ModelRun],
    *,
    pass_threshold: float = 1.0,
    weights: Weights | None = None,
    min_quality: float = 0.0,
    min_reliability: float = 0.5,
) -> list[ModelScore]:
    w = weights or Weights()
    scores: list[ModelScore] = []
    for run in runs:
        res = run.results
        n = len(res)
        oks = [r for r in res if r.ok]
        lat = sorted(r.latency_s for r in oks if not r.cached and r.latency_s > 0) or sorted(r.latency_s for r in oks)
        scores.append(
            ModelScore(
                ref=run.ref,
                provider=run.ref.split("/", 1)[0],
                status=run.status,
                n=n,
                quality=sum(r.score for r in res) / n if n else 0.0,
                pass_rate=sum(1 for r in res if r.score >= pass_threshold) / n if n else 0.0,
                reliability=len(oks) / n if n else 0.0,
                rate_limit_hits=sum(r.rate_limited for r in res),
                p50_latency=_pct(lat, 50),
                p95_latency=_pct(lat, 95),
                note=run.note,
                tier=run.tier,
                cost_per_1k=(sum(r.cost_usd for r in oks) / len(oks) * 1000) if oks else 0.0,
                spent_usd=sum(r.cost_usd for r in res if not r.cached),
            )
        )

    live = [s for s in scores if s.status == "ok" and s.p50_latency > 0]
    fastest = min((s.p50_latency for s in live), default=0.0)
    for s in scores:
        if s.status != "ok":
            s.eligible = False
            continue
        # +0.5 s baseline: sub-second jitter barely moves the score, real slowness does
        s.speed = (fastest + SPEED_BASELINE_S) / (s.p50_latency + SPEED_BASELINE_S) if s.p50_latency > 0 else 0.0
        # rate-limit pressure lowers reliability a little even when retries succeeded
        rl_penalty = min(0.3, s.rate_limit_hits / max(s.n, 1) * 0.1)
        rel = max(0.0, s.reliability - rl_penalty)
        total = w.quality + w.reliability + w.speed
        s.composite = (w.quality * s.quality + w.reliability * rel + w.speed * s.speed) / total
        s.eligible = s.quality >= min_quality and s.reliability >= min_reliability
        if not s.eligible and not s.note:
            s.note = "below min quality/reliability"
    return sorted(scores, key=lambda s: (s.eligible, s.composite, s.quality), reverse=True)


def best_value(scores: list[ModelScore], margin: float = 0.02) -> ModelScore | None:
    """Cheapest eligible model whose quality is within `margin` of the best quality."""
    eligible = [s for s in scores if s.eligible]
    if not eligible:
        return None
    top = max(s.quality for s in eligible)
    near = [s for s in eligible if s.quality >= top - margin]
    return min(near, key=lambda s: (s.cost_per_1k, -s.composite))


def build_chain(
    scores: list[ModelScore],
    size: int = 3,
    diversify: bool = True,
    optimize: str = "quality",
    margin: float = 0.02,
) -> list[ModelScore]:
    """Top `size` eligible models; guarantees a second provider when one exists,
    so a single provider outage or quota reset can't take the whole chain down.
    optimize="value" puts the best-value model first."""
    eligible = [s for s in scores if s.eligible]
    if optimize == "value" and (bv := best_value(scores, margin)):
        eligible = [bv] + [s for s in eligible if s is not bv]
    chain = eligible[:size]
    if diversify and chain and len({s.provider for s in chain}) == 1:
        other = next((s for s in eligible[size:] if s.provider != chain[0].provider), None)
        if other:
            chain = chain[: max(size - 1, 1)] + [other]
    return chain
