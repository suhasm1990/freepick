import asyncio
from pathlib import Path

import yaml

from modelpick.client import ModelPick, NoModelAvailable
from modelpick.dataset import load_task
from modelpick.report import export_env, export_litellm
from modelpick.service import EvalService, RunOptions
from modelpick.testing import FakeProvider


def run(task_paths, fake, **opts):
    async def go():
        svc = EvalService(fake.config(), transport=fake.transport(), use_cache=False)
        try:
            return await svc.run_many(task_paths, RunOptions(**opts))
        finally:
            await svc.aclose()

    return asyncio.run(go())


def test_ranking_and_outputs(examples_dir, tmp_path):
    task = load_task(examples_dir / "health_intent.yaml")
    fake = FakeProvider.for_task(task)
    [res] = run([examples_dir / "health_intent.yaml"], fake, out_root=tmp_path / "out")
    assert res["best"] == "fake/oracle"
    board = {r["ref"]: r for r in res["leaderboard"]}
    assert board["fake/dead"]["status"] == "unavailable"
    assert board["fake/wrong"]["quality"] == 0.0
    assert board["fake/flaky"]["quality"] == 1.0 and board["fake/flaky"]["rate_limit_hits"] > 0
    assert board["fake/flaky"]["composite"] < board["fake/oracle"]["composite"]
    assert "fake/dead" not in res["chain"]
    picked = yaml.safe_load(Path(res["files"]["picked"]).read_text())
    assert picked["chain"][0]["ref"] == "fake/oracle"
    assert "fake-key" not in Path(res["files"]["picked"]).read_text()  # never persist keys
    assert "fake/oracle" in Path(res["files"]["report"]).read_text()
    lite = yaml.safe_load(export_litellm(picked))
    assert lite["model_list"][0]["litellm_params"]["model"] == "openai/oracle"
    assert "MODELPICK_MODEL=oracle" in export_env(picked)


def test_unreviewed_blocks_run(examples_dir, tmp_path):
    p = examples_dir / "health_intent.yaml"
    t = load_task(p)
    t.examples[0].reviewed = False
    t.save()
    [res] = run([p], FakeProvider.for_task(t), out_root=tmp_path)
    assert "unreviewed" in res["error"]


def test_explicit_models_and_task_candidates(examples_dir, tmp_path):
    p = examples_dir / "text_to_sql.yaml"
    fake = FakeProvider.for_task(load_task(p))
    [res] = run([p], fake, models=["fake/wrong", "fake/oracle"], out_root=tmp_path)
    assert res["models_tested"] == 2 and res["best"] == "fake/oracle"


def test_client_falls_back(examples_dir):
    task = load_task(examples_dir / "health_intent.yaml")
    fake = FakeProvider.for_task(task)
    picked = {"task": "t", "system": task.system, "params": {}, "chain": [{"ref": "fake/dead"}, {"ref": "fake/oracle"}]}
    fp = ModelPick(picked, config=fake.config(), transport=fake.transport())
    out = fp.complete(task.examples[0].input)
    assert fp.last_ref == "fake/oracle" and "create_training_plan" in out
    only_dead = ModelPick({**picked, "chain": [{"ref": "fake/dead"}]}, config=fake.config(), transport=fake.transport())
    try:
        only_dead.complete("hi")
        raise AssertionError("expected failure")
    except NoModelAvailable:
        pass


def test_speed_score_ignores_jitter_but_sees_real_slowness():
    from modelpick.runner import ExampleResult, ModelRun
    from modelpick.scoring import score_runs

    def run(ref, lat):
        return ModelRun(ref, results=[ExampleResult("e", True, 1.0, "", "x", lat, 0)])

    scores = {s.ref: s for s in score_runs([run("a/fast", 0.0001), run("a/jitter", 0.0004), run("a/slow", 4.0)])}
    assert scores["a/jitter"].speed > 0.99
    assert scores["a/slow"].speed < 0.15
