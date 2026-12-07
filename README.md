# modelpick

**Eval-driven model picker. Finds the best model for *your* task, free ones first, and serves it with automatic fallback.**

Leaderboards rank models on someone else's benchmark. modelpick answers one question for your exact
workload: *which model should I use for this, what does it cost, and what's my backup?* By default it only
tests free models your keys can reach (`--free`); add `--paid` to compare paid models with a hard budget,
or both to see whether paying actually buys you anything.

```bash
uvx modelpick init ev                                   # example task: smart EV charger decisions
uvx modelpick gen ev_charging.yaml --mode rules -n 50   # 50 exactly-labeled examples in 1 second
uvx modelpick run ev_charging.yaml                      # test every free model your keys reach
```

```
 #  model                                         score  qual  pass  rel  p50s
 1  groq/<model-a>                                0.952  0.96   94% 100%   0.4
 2  nvidia/<model-b>                              0.931  0.94   92% 100%   1.1
 3  openrouter/<model-c>:free                     0.874  0.90   88%  95%   2.3
 ...
Best: groq/<model-a>
Chain: groq/<model-a> → nvidia/<model-b> → openrouter/<model-c>:free
```

```python
from modelpick import ModelPick
pick = ModelPick.load("modelpick-out/ev-charging/picked.yaml")
pick.complete("Time now: 13:00. Solar 5.2 kW. House 1.1 kW. Car 41% (target 80%) ...")  # falls back automatically
```

## Why modelpick

| | Free-tier routers | Eval frameworks | **modelpick** |
|---|---|---|---|
| Finds free models from your keys | ✓ | ✗ | ✓ |
| Free vs. paid side by side, with cost per 1k calls and a hard budget | ✗ | partly | ✓ |
| Ranks them on **your** data | ✗ | ✓ | ✓ |
| Scores rate limits + reliability, not just accuracy | ✗ | ✗ | ✓ |
| Helps you **build** the eval set (rules, teacher models, review) | ✗ | partly | ✓ |
| Ships the result as a fallback chain (Python, HTTP, LiteLLM) | partly | ✗ | ✓ |
| MCP server so agents can run evals in parallel | ✗ | ✗ | ✓ |
| CI gate for prompt changes | ✗ | partly | ✓ |

## Install

```bash
uv tool install "modelpick[all]"      # CLI + MCP + HTTP server + JSON schema
# or run without installing:
uvx modelpick --help
# library use:
uv add modelpick
```

Supports Python 3.10 to 3.15 (incl. free-threaded 3.15t). Developed on 3.15.

## Keys

Free tiers: `OPENROUTER_API_KEY`, `NVIDIA_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `CEREBRAS_API_KEY`,
`MISTRAL_API_KEY`. Paid: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, plus OpenRouter's paid
models. Comma-separate several keys for one provider and modelpick rotates them on 429s. A paid key for a
"free" provider (e.g. Groq) can be marked `tier: paid` in `modelpick.yaml`.
Any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, a company gateway) goes in `modelpick.yaml`;
see [`modelpick.example.yaml`](modelpick.example.yaml). Keys are never written to output files.

```bash
modelpick providers             # which keys were found, and their tier
modelpick discover              # free chat models they reach
modelpick discover --paid       # paid ones, with $/1M token prices
```

## Building the eval set (the hard part, made easy)

Every example is `input` + `expected`. Three ways to make them:

**1. Rules: exact labels from your own logic.** Best when the right answer is computable.
Write a labeler once, generate hundreds of correct examples, including edge cases you list.

```bash
modelpick gen ev_charging.yaml --mode rules -n 100
```

The EV example's [labeler](src/modelpick/examples/ev_labeler.py) is ~30 lines of charging policy
(target reached, departure deadline, solar surplus → amps, off-peak).

**2. Draft: a strong teacher model writes examples; a second teacher cross-checks.**

```bash
modelpick gen health_intent.yaml --mode draft -n 30 \
  --teacher openrouter/<strong-model> --teacher nvidia/<another-model> \
  --focus "ambiguous dates and swaps between workout types"
```

**3. Label: bring real inputs (chat logs, tickets), teachers label them.**

```bash
modelpick gen health_intent.yaml --mode label --inputs real_messages.txt --teacher groq/<model>
```

LLM-made examples are saved `reviewed: false`. Review them in the terminal, with disagreements first:

```bash
modelpick review health_intent.yaml   # [a]ccept [e]dit [r]eject [A]ccept all where teachers agreed
```

`modelpick run` refuses unreviewed data unless you pass `--allow-unreviewed`.

## Bundled examples

| `modelpick init <name>` | Task | Grader |
|---|---|---|
| `ev` | Smart EV charger: charge / wait / stop + amps from solar, house load, SOC, departure, TOU rate | JSON fields, amps ±1, rules generator |
| `health-intent` | AI Health Tracker chatbot routing: intent, activity, event date | JSON fields |
| `health-coach` | AI Health Tracker coach replies from imported run/walk data | LLM judge rubric + word-limit gate |
| `sql` | Text-to-SQL over a shop schema | **Executes** the SQL and compares results |

## Running evals

```bash
modelpick run ev_charging.yaml health_intent.yaml text_to_sql.yaml   # tasks run in parallel
modelpick run health_coach.yaml --judge openrouter/<strong-model>
modelpick run task.yaml --models groq/a,nvidia/b --weights 0.8,0.15,0.05 --chain-size 2
```

### Free, paid, or both

```bash
modelpick run task.yaml                       # --free (default): costs nothing
modelpick run task.yaml --paid --budget 2     # paid models only, hard cap $2.00
modelpick run task.yaml --free --paid --optimize value   # compare both; cheapest near-best first
```

Paid runs print an estimate first and refuse to start if it exceeds `--budget` (default $1). During the
run every paid call reserves its worst-case cost before it is sent, so concurrent calls can't overshoot.
The leaderboard adds `$/1k calls`; the report names the **best value** model (cheapest within 2 quality
points of the top). Prices come from `modelpick.yaml` `prices:`, the provider's own `/models`, or
OpenRouter's public price catalog; a paid model with no known price is skipped, never guessed.

How it stays fast and cheap: each model is **probed** with 2 examples first and dead ones are dropped;
requests are paced **per key** at the provider's RPM; all tasks share one client pool; results are
**cached** (re-runs cost nothing).

Score = `0.7·quality + 0.2·reliability (minus a rate-limit penalty) + 0.1·speed`. Models under
`--min-quality` (default 0.3) never enter the chain. The chain always includes a second provider
when one qualifies, so one outage can't take you down.

Output in `modelpick-out/<task>/`: `report.md` (leaderboard + where the winner missed),
`results.json` (every call), `picked.yaml` (the chain, no secrets).

## Using the result

```python
pick = ModelPick.load("modelpick-out/health-intent/picked.yaml")
pick.complete("pause my plan, I'm travelling for 2 weeks")
await pick.achat([...])                     # async
pick.last_ref                               # which model actually answered
```

```bash
modelpick ask picked.yaml "how many km did I walk this month?"
modelpick export picked.yaml --format litellm > litellm.yaml   # ordered fallbacks for LiteLLM proxy
modelpick serve modelpick-out/*/picked.yaml --port 4141         # OpenAI-compatible: model="ev-charging"
```

## Agents and MCP

```bash
claude mcp add modelpick -- uvx --from "modelpick[agents]" modelpick mcp      # Claude Code
modelpick mcp --http --port 8765                                            # streamable HTTP
```

Claude Desktop / Cursor:

```json
{"mcpServers": {"modelpick": {"command": "uvx", "args": ["--from", "modelpick[agents]", "modelpick", "mcp"]}}}
```

Tools: `list_providers`, `discover_models`, `task_info`, `describe_task_format`, `start_eval`
(background jobs, many in parallel), `job_status`, `job_result`, `run_eval_now`, `generate_examples`,
`review_examples`, `resolve_examples`, `ask`, `read_report`. An agent can draft a dataset, show you the
uncertain examples, apply your corrections, start three evals at once and wire the winner into your app.

Every CLI command that matters has `--json` for scripts and agents.

## CI gate for your own prompts

Fail a PR when a prompt or task change makes the best model worse:

```yaml
- uses: suhasm1990/modelpick@v0
  with:
    tasks: evals/health_intent.yaml evals/ev_charging.yaml
    fail-under: "0.9"
  env:
    GROQ_API_KEY: ${{ secrets.GROQ_API_KEY }}
```

Or anywhere: `modelpick run evals/*.yaml --fail-under 0.9`.

## Extending

**Grader** (in your code or a plugin package):

```python
from modelpick.graders import Grade, register_grader

@register_grader("no_pii")
async def no_pii(ctx, cfg, output, example):
    return Grade(0.0, "found SSN") if re.search(r"\d{3}-\d{2}-\d{4}", output) else Grade(1.0)
```

**Provider**:

```python
from modelpick.providers import ProviderSpec, register_provider
register_provider(ProviderSpec("sambanova", "https://api.sambanova.ai/v1", ("SAMBANOVA_API_KEY",), rpm=20))
```

Plugin packages expose either through entry points (`modelpick.graders`, `modelpick.providers`), so
`uv add modelpick-myplugin` is all a user needs.

**Testing without quota**: `modelpick.testing.FakeProvider` serves models with known behaviour
(`oracle`, `noisy-70`, `slow`, `flaky`, `wrong`, `dead`) for any task.

## How this repo protects itself

Every PR runs 6 checks (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

1. **Lint + format** (ruff).
2. **Tests** on the oldest and newest supported Python (3.10 and 3.15), with a coverage floor. The rest
   of the matrix (3.11 to 3.14, free-threaded 3.15t, macOS, Windows) runs weekly, on demand and before
   every release.
3. **Self-eval gate**: modelpick evaluates fake models of known quality on every bundled example and
   checks [`expectations.yaml`](tests/selfeval/expectations.yaml): the oracle must win, dead models
   must be excluded, quality must land in range, the EV generator must be byte-stable, and in paid mode
   the cheap model must win best value, unpriced models must be skipped and spend must stay bounded. A change that
   breaks grading, scoring, ranking or data generation can't merge. The leaderboard is posted to the
   job summary.
4. **Package smoke test**: build the wheel, install it in a clean env, run the CLI.
5. **`all-green`**: one required check for branch protection.

A weekly **live eval** runs the examples against real free models (secrets never exposed to PRs),
and tagged releases re-run everything before publishing to PyPI via trusted publishing.

## Development

```bash
uv sync --all-extras
uv run pytest                 # everything, incl. self-eval
uv run pytest -m selfeval     # just the gate
uv run ruff check src tests && uv run ruff format src tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Roadmap

- Scheduled re-evaluation with drift alerts when the best free model changes or disappears
- Tool-calling and multi-turn agent tasks
- Companion project: a transaction layer for agent tool calls (idempotency, dry-run, approvals, undo)

MIT licensed.
