import asyncio

from modelpick.dataset import load_task
from modelpick.gen import gen_draft, gen_rules, read_inputs
from modelpick.service import EvalService
from modelpick.testing import FakeProvider


def test_rules_generation_is_deterministic_and_correct(examples_dir):
    task = load_task(examples_dir / "ev_charging.yaml")
    a = gen_rules(task, 30, seed=1)
    b = gen_rules(task, 30, seed=1)
    assert [e.id for e in a] == [e.id for e in b]
    assert len(a) == 30 and all(e.reviewed for e in a)
    edge = [e for e in a if e.meta["source"] == "rules:edge"]
    assert edge[0].expected == {"action": "stop", "amps": 0, "mode": "target_reached"}
    by_fields = {e.input: e.expected for e in edge}
    assert any(v == {"action": "charge", "amps": 6, "mode": "solar"} for v in by_fields.values())
    assert any(v["mode"] == "deadline" for v in by_fields.values())


def test_labeler_rules():
    import importlib.util
    from importlib import resources

    path = resources.files("modelpick") / "examples" / "ev_labeler.py"
    spec = importlib.util.spec_from_file_location("ev_labeler", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = {"now": "12:00", "depart": "18:00", "car_soc": 60, "target_soc": 80, "rate_period": "peak"}
    assert mod.label({**base, "solar_kw": 5.0, "house_kw": 1.0}) == {"action": "charge", "amps": 16, "mode": "solar"}
    assert mod.label({**base, "solar_kw": 1.0, "house_kw": 1.0}) == {"action": "wait", "amps": 0, "mode": "wait"}
    assert mod.label({**base, "solar_kw": 1.0, "house_kw": 1.0, "rate_period": "off_peak"})["mode"] == "off_peak"
    assert (
        mod.label(
            {**base, "solar_kw": 0, "house_kw": 1, "car_soc": 10, "target_soc": 90, "now": "17:00", "depart": "18:00"}
        )["mode"]
        == "deadline"
    )


def _svc(fake):
    return EvalService(fake.config(), transport=fake.transport(), use_cache=False)


def test_draft_with_cross_check_flags_disagreement(examples_dir):
    task = load_task(examples_dir / "health_intent.yaml")
    fake = FakeProvider.for_task(task)

    async def go():
        svc = _svc(fake)
        try:
            return await gen_draft(svc.runner.chat_text, task, 5, ["fake/oracle", "fake/wrong"])
        finally:
            await svc.aclose()

    new = asyncio.run(go())
    assert len(new) == 5 and all(not e.reviewed for e in new)
    assert all(e.meta.get("agreement") is False for e in new)  # 'wrong' teacher disagrees


def test_label_mode_and_service_save(examples_dir):
    task_path = examples_dir / "health_intent.yaml"
    raw = examples_dir / "inputs.txt"
    raw.write_text("first real message\n\nsecond real message\n")
    fake = FakeProvider.for_task(load_task(task_path))

    async def go():
        svc = _svc(fake)
        try:
            return await svc.generate(
                task_path, "label", teachers=["fake/oracle", "fake/oracle"], inputs=read_inputs(raw)
            )
        finally:
            await svc.aclose()

    res = asyncio.run(go())
    assert res["added"] == 2 and res["disagreements"] == 0
    reloaded = load_task(task_path)
    assert len(reloaded.unreviewed) == 2


def test_read_inputs_blocks(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("line one\nstill one\n---\nsecond\n")
    assert read_inputs(p) == ["line one\nstill one", "second"]
