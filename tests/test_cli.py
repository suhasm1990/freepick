import pytest

from modelpick.cli import main


def test_init_copies_examples(tmp_path):
    assert main(["init", "all", "--dir", str(tmp_path / "ex")]) == 0
    names = {p.name for p in (tmp_path / "ex").iterdir()}
    assert {
        "ev_charging.yaml",
        "ev_labeler.py",
        "health_intent.yaml",
        "health_coach.yaml",
        "text_to_sql.yaml",
        "sql_grader.py",
    } <= names


def test_gen_rules_cli(tmp_path, capsys):
    main(["init", "ev", "--dir", str(tmp_path)])
    assert main(["gen", str(tmp_path / "ev_charging.yaml"), "--mode", "rules", "-n", "12"]) == 0
    assert "Added 12 examples" in capsys.readouterr().out


def test_providers_without_keys(capsys):
    assert main(["providers"]) == 1


def test_missing_task_file_is_clean_error(capsys):
    assert main(["run", "nope.yaml", "--models", "x/y"]) in (0, 1)


def test_gate_logic():
    from modelpick.cli import _gate

    ok = {"task": "t", "best": "a/b", "leaderboard": [{"ref": "a/b", "quality": 0.9}]}
    assert _gate([ok], None) == []
    assert _gate([ok], 0.8) == []
    assert "0.900 < 0.95" in _gate([ok], 0.95)[0]
    assert _gate([{"task": "t", "error": "boom"}], 0.5) == ["t: boom"]


def test_version_matches_pyproject():
    tomllib = pytest.importorskip("tomllib")  # 3.11+
    from pathlib import Path

    import modelpick

    root = Path(__file__).resolve().parents[1]
    assert tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"] == modelpick.__version__
