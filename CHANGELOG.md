# Changelog

## 0.1.0 (unreleased)

- Renamed from freepick to modelpick: eval-driven model picker, free models first
- `--free` (default) / `--paid` / both: OpenAI, Anthropic, DeepSeek and OpenRouter paid models with
  prices from config, provider or public catalog; cost per 1k calls; best-value pick; `--optimize value`
- Budget guard: pre-run estimate, `--budget` hard cap with per-call reservation, scoped per run/job
- CI: PRs test 3.10 + 3.15; full matrix weekly and before release

- Free-model discovery across OpenRouter, NVIDIA NIM, Groq, Cerebras, Mistral, Gemini and custom OpenAI-compatible endpoints
- Eval runner with probe phase, per-key pacing, key rotation, retries and SQLite cache
- Graders: exact, contains, regex, json (fields/weights/tolerance/schema), python, judge, max_words, all; plugin registry
- Composite scoring (quality, reliability with rate-limit penalty, smoothed speed) and provider-diverse fallback chains
- Data generation: rules (exact labels), teacher draft, teacher label, multi-teacher cross-checks, interactive review
- Runtime client with fallback and cooldown; OpenAI-compatible `serve`; MCP server with parallel background jobs
- CI: lint, tests on 3.10-3.15 (+3.15t, macOS, Windows), self-eval regression gate, wheel smoke test, live weekly eval
