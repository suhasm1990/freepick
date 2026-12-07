import asyncio

import httpx
import pytest

from modelpick.cli import _tiers
from modelpick.dataset import load_task
from modelpick.llm import ProviderClient
from modelpick.pricing import Budget, Catalog, PriceBook
from modelpick.providers import resolve_providers
from modelpick.runner import current_budget
from modelpick.service import EvalService, RunOptions
from modelpick.testing import FakeProvider


def _svc(fake):
    return EvalService(fake.config(), transport=fake.transport(), use_cache=False)


def _run(coro_fn, fake):
    async def go():
        svc = _svc(fake)
        try:
            return await coro_fn(svc)
        finally:
            await svc.aclose()

    return asyncio.run(go())


@pytest.fixture
def intent(examples_dir):
    path = examples_dir / "health_intent.yaml"
    return path, FakeProvider.for_task(load_task(path))


def test_discovery_respects_tiers_and_skips_unpriced(intent):
    _, fake = intent

    async def go(svc):
        free, _ = await svc.discover(tiers=("free",))
        paid, _ = await svc.discover(tiers=("paid",))
        both, _ = await svc.discover(tiers=("free", "paid"))
        return free, paid, both

    free, paid, both = _run(go, fake)
    assert {m.tier for m in free} == {"free"} and "fake/oracle" in {m.ref for m in free}
    paid_refs = {m.ref: m for m in paid}
    assert set(paid_refs) == {"fakepaid/premium", "fakepaid/budget-pro"}  # unpriced skipped
    assert paid_refs["fakepaid/premium"].price == (10.0, 30.0)
    assert len(both) == len(free) + len(paid)


def test_paid_run_tracks_cost_and_best_value(intent, tmp_path):
    path, fake = intent
    opts = RunOptions(tiers=("paid",), out_root=tmp_path, budget_usd=5.0)
    [res] = _run(lambda svc: svc.run_many([path], opts), fake)
    board = {s["ref"]: s for s in res["leaderboard"]}
    assert res["best_value"] == "fakepaid/budget-pro"
    assert board["fakepaid/premium"]["cost_per_1k"] > 10 * board["fakepaid/budget-pro"]["cost_per_1k"] > 0
    assert 0 < res["spent_usd"] < 5.0
    assert "fakepaid/unpriced" not in board


def test_free_model_wins_value_when_quality_ties(intent, tmp_path):
    path, fake = intent
    opts = RunOptions(tiers=("free", "paid"), out_root=tmp_path, budget_usd=5.0, optimize="value")
    [res] = _run(lambda svc: svc.run_many([path], opts), fake)
    assert res["best_value"] == "fake/oracle"
    assert res["chain"][0] == "fake/oracle"
    picked = (tmp_path / "health-intent" / "picked.yaml").read_text()
    assert "cost_per_1k_calls_usd" in picked and "fake-paid-key" not in picked


def test_estimate_over_budget_refuses_before_spending(intent, tmp_path):
    path, fake = intent
    opts = RunOptions(tiers=("paid",), out_root=tmp_path, budget_usd=0.0001)
    [res] = _run(lambda svc: svc.run_many([path], opts), fake)
    assert "exceeds --budget" in res["error"]
    assert fake.calls <= 2  # only /models discovery, no chat calls


def test_hard_cap_blocks_calls_once_reached(intent):
    path, fake = intent

    async def go(svc):
        await svc.discover(tiers=("paid",))
        token = current_budget.set(Budget(0.0))
        try:
            res, _ = await svc.runner.call("fakepaid/premium", [{"role": "user", "content": "hi"}], {"max_tokens": 50})
        finally:
            current_budget.reset(token)
        return res

    res = _run(go, fake)
    assert not res.ok and "budget" in res.error


def test_budget_reservations():
    b = Budget(1.0)
    assert b.try_reserve(0.6) and not b.try_reserve(0.5)
    b.release(0.6)
    b.add(0.9)
    assert not b.try_reserve(0.2) and b.refused == 2
    pb = PriceBook()
    pb.set("x/free", "free", None)
    pb.set("x/paid", "paid", (2.0, 8.0))
    assert pb.cost("x/free", {"prompt_tokens": 1000}) == 0
    assert pb.cost("x/paid", {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}) == pytest.approx(6.0)


def test_catalog_matching():
    cat = Catalog.from_entries(
        [
            {"id": "anthropic/claude-sonnet-4.5", "pricing": {"prompt": "0.000003", "completion": "0.000015"}},
            {"id": "openai/gpt-x-mini", "pricing": {"prompt": "0.0000002", "completion": "0.0000008"}},
            {"id": "meta/llama-free:free", "pricing": {"prompt": "0", "completion": "0"}},
        ]
    )
    assert cat.lookup("anthropic", "claude-sonnet-4-5-20250929") == pytest.approx((3.0, 15.0))
    assert cat.lookup("openai", "gpt-x-mini") == pytest.approx((0.2, 0.8))
    assert cat.lookup("openai", "unknown-model") is None


def test_paid_providers_and_key_headers(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    provs = {p.name: p for p in resolve_providers({})}
    assert provs["anthropic"].spec.tier == "paid" and provs["openai"].spec.tier == "paid"
    seen = {}

    async def handler(req: httpx.Request):
        seen.update(req.headers)
        return httpx.Response(200, json={"data": [{"id": "claude-x"}]})

    async def go():
        c = ProviderClient(provs["anthropic"], transport=httpx.MockTransport(handler))
        try:
            await c.list_models()
        finally:
            await c.aclose()

    asyncio.run(go())
    assert seen["x-api-key"] == "sk-ant-test" and seen["authorization"] == "Bearer sk-ant-test"
    assert seen["anthropic-version"]


def test_paid_key_tier_override(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk")
    [groq] = [p for p in resolve_providers({"providers": {"groq": {"tier": "paid"}}}) if p.name == "groq"]
    assert groq.spec.tier == "paid"
    [default] = [p for p in resolve_providers({}) if p.name == "groq"]
    assert default.spec.tier == "free"


def test_cli_tier_flags():
    class A:
        free = paid = False

    a = A()
    assert _tiers(a) == ("free",)
    a.paid = True
    assert _tiers(a) == ("paid",)
    a.free = True
    assert _tiers(a) == ("free", "paid")
