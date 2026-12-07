import shutil
from importlib import resources
from pathlib import Path

import pytest

EXAMPLES = Path(str(resources.files("freepick") / "examples"))


@pytest.fixture
def examples_dir(tmp_path: Path) -> Path:
    """A writable copy of the bundled examples."""
    dest = tmp_path / "examples"
    shutil.copytree(EXAMPLES, dest)
    return dest


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch, tmp_path):
    for var in [
        "OPENROUTER_API_KEY",
        "NVIDIA_API_KEY",
        "NIM_API_KEY",
        "GROQ_API_KEY",
        "CEREBRAS_API_KEY",
        "MISTRAL_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
