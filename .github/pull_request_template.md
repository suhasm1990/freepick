## What and why

<!-- One or two sentences. Link the issue if there is one. -->

## Checklist

- [ ] `uv run pytest` passes locally (includes the self-eval gate)
- [ ] `uv run ruff check src tests && uv run ruff format --check src tests`
- [ ] New provider/grader/feature has a test (fake provider is in `modelpick.testing`)
- [ ] If `tests/selfeval/expectations.yaml` changed: explained below why the new behaviour is better
- [ ] README / TASK_FORMAT updated if user-facing behaviour changed
