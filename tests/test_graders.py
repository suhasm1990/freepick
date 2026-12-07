import asyncio

import pytest

from modelpick.dataset import Example
from modelpick.graders import Grade, GradeContext, clean, extract_json, grade, grader_types, register_grader


def g(cfg, output, expected, **kw):
    ctx = GradeContext(fn_cache={}, **kw)
    return asyncio.run(grade(ctx, cfg, output, Example(id="x", input="q", expected=expected)))


def test_clean_strips_think_and_fences():
    assert clean('<think>hmm</think>\n```json\n{"a": 1}\n```') == '{"a": 1}'


def test_extract_json_finds_embedded_object():
    assert extract_json('Sure! Here: {"a": {"b": "}"}} done') == {"a": {"b": "}"}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_exact_normalizes():
    assert g({"type": "exact"}, "  Billing. ", "billing").score == 1.0
    assert g({"type": "exact"}, "bug", "billing").score == 0.0


def test_contains_all_and_any():
    assert g({"type": "contains"}, "refund issued in 3 days", ["refund", "3 days"]).score == 1.0
    assert g({"type": "contains"}, "refund issued", ["refund", "3 days"]).score == 0.5
    assert g({"type": "contains", "mode": "any"}, "refund", ["refund", "x"]).score == 1.0


def test_regex():
    assert g({"type": "regex", "pattern": r"\d{4}-\d{2}"}, "on 2026-12", None).score == 1.0


def test_json_weights_tolerance_and_nulls():
    cfg = {"type": "json", "weights": {"action": 2}, "tolerance": {"amps": 1}}
    exp = {"action": "charge", "amps": 12, "mode": "solar"}
    assert g(cfg, '{"action":"charge","amps":13,"mode":"solar"}', exp).score == 1.0
    r = g(cfg, '{"action":"charge","amps":20,"mode":"solar"}', exp)
    assert r.score == pytest.approx(3 / 4) and "amps" in r.reason
    assert g({"type": "json"}, '{"event_date": null}', {"event_date": None}).score == 1.0
    assert g({"type": "json"}, "not json", exp).score == 0.0


def test_json_schema():
    cfg = {"type": "json", "schema": {"type": "object", "required": ["a"]}}
    assert g(cfg, '{"b": 1}', None).score == 0.0
    assert g(cfg, '{"a": 1}', None).score == 1.0


def test_python_grader(examples_dir):
    cfg = {"type": "python", "fn": "sql_grader.py:grade"}
    good = g(
        cfg,
        "SELECT COUNT(*) FROM customers WHERE city='San Jose'",
        "SELECT COUNT(*) FROM customers WHERE city = 'San Jose'",
        base_dir=examples_dir,
    )
    assert good.score == 1.0
    bad = g(cfg, "DELETE FROM customers", "SELECT 1", base_dir=examples_dir)
    assert bad.score == 0.0 and "read-only" in bad.reason


def test_all_with_gate_and_judge():
    async def judge(_msgs):
        return '{"score": 9, "reason": "good"}'

    cfg = {"type": "all", "graders": [{"type": "max_words", "max": 5, "gate": True}, {"type": "judge"}]}
    assert g(cfg, "short and sweet", "desc", judge=judge).score == pytest.approx(0.95)
    assert g(cfg, "this answer is far too long to pass", "desc", judge=judge).score == 0.0


def test_judge_without_model_is_zero_with_reason():
    r = g({"type": "judge"}, "x", "y")
    assert r.score == 0.0 and "judge" in r.reason


def test_custom_grader_registration():
    @register_grader("starts_with_yes")
    async def _sw(ctx, cfg, output, ex):
        return Grade(1.0 if output.lower().startswith("yes") else 0.0)

    assert "starts_with_yes" in grader_types()
    assert g({"type": "starts_with_yes"}, "Yes indeed", None).score == 1.0


def test_unknown_grader_raises():
    with pytest.raises(ValueError):
        g({"type": "nope"}, "x", None)
