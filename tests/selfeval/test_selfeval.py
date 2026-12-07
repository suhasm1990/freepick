"""Self-eval regression gate (runs in CI on every PR).

Runs modelpick end to end on every bundled example task against the fake
provider, whose models have KNOWN quality, then checks the results against
tests/selfeval/expectations.yaml. If a change breaks discovery, grading,
scoring, ranking, fallback chains or data generation, this fails before merge.

Intentional behaviour changes: update expectations.yaml in the same PR and
explain why in the description (CI posts the new leaderboard as a summary).
"""

import asyncio
import hashlib
import json
import os
from pathlib import Path

import pytest
import yaml

from modelpick.dataset import load_task
from modelpick.gen import gen_rules
from modelpick.service import EvalService, RunOptions
from modelpick.testing import FakeProvider

HERE = Path(__file__).parent
EXPECT = yaml.safe_load((HERE / "expectations.yaml").read_text())
pytestmark = pytest.mark.selfeval


def _dataset_hash(examples) -> str:
    blob = json.dumps([[e.input, e.expected] for e in examples], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@pytest.fixture(scope="module")
def selfeval_results(tmp_path_factory):
    root = tmp_path_factory.mktemp("selfeval")
    import shutil
    from importlib import resources

    shutil.copytree(Path(str(resources.files("modelpick") / "examples")), root / "ex")
    ev = load_task(root / "ex" / "ev_charging.yaml")
    ev.examples = gen_rules(ev, EXPECT["ev_rules"]["n"], seed=EXPECT["ev_rules"]["seed"])
    ev.save()
    paths = [root / "ex" / f for f in EXPECT["tasks"]]
    tasks = [load_task(p) for p in paths]
    fake = FakeProvider.for_task(*tasks)

    async def go():
        svc = EvalService(fake.config(), transport=fake.transport(), use_cache=False)
        try:
            return await svc.run_many(paths, RunOptions(out_root=root / "out", judge="fake/oracle"))
        finally:
            await svc.aclose()

    results = {r["task"]: r for r in asyncio.run(go())}
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            for name, r in results.items():
                f.write(f"\n### self-eval: {name}\n\n")
                if "error" in r:
                    f.write(f"ERROR: {r['error']}\n")
                    continue
                f.write("| model | composite | quality | reliability |\n|---|---|---|---|\n")
                for s in r["leaderboard"]:
                    f.write(f"| {s['ref']} | {s['composite']} | {s['quality']} | {s['reliability']} |\n")
    return results, ev


def test_ev_rules_dataset_is_stable(selfeval_results):
    _, ev = selfeval_results
    assert _dataset_hash(ev.examples) == EXPECT["ev_rules"]["dataset_hash"], (
        "EV generator/labeler output changed. If intended, update ev_rules.dataset_hash."
    )


def test_every_task_ran(selfeval_results):
    results, _ = selfeval_results
    for name in EXPECT["per_task"]:
        assert "error" not in results[name], results[name].get("error")


@pytest.mark.parametrize("task", list(EXPECT["per_task"]))
def test_task_expectations(selfeval_results, task):
    results, _ = selfeval_results
    res, exp = results[task], EXPECT["per_task"][task]
    board = {s["ref"]: s for s in res["leaderboard"]}
    assert res["best"] == exp["best"]
    assert res["chain"][: len(exp["chain_prefix"])] == exp["chain_prefix"]
    for ref, bounds in exp["quality"].items():
        lo, hi = bounds
        assert lo <= board[ref]["quality"] <= hi, f"{ref} quality {board[ref]['quality']} not in {bounds}"
    for ref in exp.get("unavailable", []):
        assert board[ref]["status"] == "unavailable"
    order = [s["ref"] for s in res["leaderboard"]]
    for better, worse in exp.get("ranks_above", []):
        assert order.index(better) < order.index(worse), f"{better} should rank above {worse}"


@pytest.fixture(scope="module")
def paid_results(tmp_path_factory):
    import shutil
    from importlib import resources

    from modelpick import pricing, service

    root = tmp_path_factory.mktemp("paid")
    shutil.copytree(Path(str(resources.files("modelpick") / "examples")), root / "ex")
    path = root / "ex" / EXPECT["paid_mode"]["task"]
    fake = FakeProvider.for_task(load_task(path))
    orig = service.fetch_catalog

    async def empty(_t=None):
        return pricing.Catalog()

    service.fetch_catalog = empty
    try:

        async def go(tiers, optimize):
            svc = EvalService(fake.config(), transport=fake.transport(), use_cache=False)
            try:
                opts = RunOptions(tiers=tiers, optimize=optimize, budget_usd=1.0, out_root=root / "out")
                return (await svc.run_many([path], opts))[0]
            finally:
                await svc.aclose()

        return asyncio.run(go(("paid",), "quality")), asyncio.run(go(("free", "paid"), "value"))
    finally:
        service.fetch_catalog = orig


def test_paid_mode_expectations(paid_results):
    paid, both = paid_results
    exp = EXPECT["paid_mode"]
    board = {s["ref"]: s for s in paid["leaderboard"]}
    assert paid["best_value"] == exp["paid_only"]["best_value"]
    for ref in exp["paid_only"]["excluded"]:
        assert ref not in board
    for cheap, pricey in exp["paid_only"]["cheaper_than"]:
        assert board[cheap]["cost_per_1k"] < board[pricey]["cost_per_1k"]
    assert 0 < paid["spent_usd"] <= exp["paid_only"]["max_spend_usd"]
    assert both["best_value"] == exp["free_and_paid"]["best_value"]
    assert both["chain"][0] == exp["free_and_paid"]["chain_first_when_value"]
