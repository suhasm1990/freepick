# Contributing to modelpick

Thanks for helping. The repo is set up so most contributions are one file plus one test.

## Setup

```bash
git clone https://github.com/suhasm1990/modelpick && cd modelpick
uv sync --all-extras          # uses .python-version (3.15) and uv.lock
uv run pre-commit install --hook-type pre-commit --hook-type pre-push   # optional
uv run pytest
```

## Common contributions

**New provider.** Add a `ProviderSpec` to `BUILTIN` in `src/modelpick/providers.py` (base URL, env
var names, default RPM, and an `is_free` filter if only some models are free). Add a discovery test
with `httpx.MockTransport`. If the provider isn't widely used, publish it as a plugin instead via
the `modelpick.providers` entry point.

**New grader.** Add a `@register_grader("name")` function in `src/modelpick/graders.py`, a row in
`src/modelpick/TASK_FORMAT.md`, and a test in `tests/test_graders.py`.

**New example task.** Add the YAML (and any labeler/grader file) to `src/modelpick/examples/`,
register it in `EXAMPLES` in `cli.py`, and add it to `tests/selfeval/expectations.yaml` so CI
guards it.

## The self-eval gate

`tests/selfeval` runs modelpick end to end against `modelpick.testing.FakeProvider`, whose models
have known quality. If your change legitimately alters rankings, scores or generated data, update
`expectations.yaml` **in the same PR** and explain why the new behaviour is better. Reviewers treat
unexplained expectation changes as regressions.

## Standards

- `uv run ruff check src tests && uv run ruff format src tests`
- Tests must not touch the network or need API keys (use `FakeProvider`).
- Never log, print or persist API keys.
- Keep core dependencies to `httpx` and `pyyaml`; anything heavier is an optional extra.

## Releasing (maintainers)

Bump `__version__` in `src/modelpick/__init__.py` and `pyproject.toml`, update `CHANGELOG.md`,
tag `vX.Y.Z`, push the tag. The release workflow re-runs the full suite and publishes to PyPI via
trusted publishing.
