# Changelog

## 0.1.0 (unreleased)

- Free-model discovery across OpenRouter, NVIDIA NIM, Groq, Cerebras, Mistral, Gemini and custom OpenAI-compatible endpoints
- Eval runner with probe phase, per-key pacing, key rotation, retries and SQLite cache
- Graders: exact, contains, regex, json (fields/weights/tolerance/schema), python, judge, max_words, all; plugin registry
- Composite scoring (quality, reliability with rate-limit penalty, smoothed speed) and provider-diverse fallback chains
- Data generation: rules (exact labels), teacher draft, teacher label, multi-teacher cross-checks, interactive review
- Runtime client with fallback and cooldown; OpenAI-compatible `serve`; MCP server with parallel background jobs
- CI: lint, tests on 3.10-3.15 (+3.15t, macOS, Windows), self-eval regression gate, wheel smoke test, live weekly eval
