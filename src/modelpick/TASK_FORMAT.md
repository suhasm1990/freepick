# modelpick task file format

A task is one YAML file. Paths inside it (python graders, labelers) are relative to the file.

```yaml
name: health-intent                 # used for output folder and serve/MCP model name
description: What the model must do  # also used by teacher models when generating data
system: |                           # system prompt for the model under test
  ...
params: {temperature: 0, max_tokens: 300}   # passed to /chat/completions
grader: {type: json, fields: [intent]}      # default grader (examples may override)
pass_threshold: 1.0                 # score >= this counts as a pass
judge: provider/model               # optional: model for `judge` graders
teacher: provider/model             # optional: default model for `modelpick gen`
models: [groq/x, nvidia/y]          # optional: fixed candidates instead of discovery
examples:
  - input: user message             # or `messages: [{role, content}, ...]`
    expected: {intent: pause_plan}  # shape depends on the grader
    grader: {type: exact}           # optional per-example override
    reviewed: false                 # set by generators until you approve it
gen:                                # optional: rules-based data generation
  seed: 7
  label: my_labeler.py:label        # fields dict -> expected (or None to skip)
  template: "Solar {solar_kw} kW, car {car_soc}%"
  fields:
    solar_kw: {type: float, min: 0, max: 8, step: 0.1}
    car_soc: {type: int, min: 10, max: 95}
    mode: {choice: [a, b]}
    at: {type: time, min: "06:00", max: "22:00", step_min: 15}
    flag: {type: bool, p_true: 0.3}
  edge_cases: [{car_soc: 95}]       # always generated first
```

## Graders

| type | expected | options |
|---|---|---|
| `exact` | string | case/punctuation/whitespace-insensitive |
| `contains` | string or list | `mode: all/any` |
| `regex` | pattern (or `pattern:`) | |
| `json` | object | `fields`, `weights`, `tolerance` (numeric), `schema` (JSON Schema) |
| `python` | anything | `fn: file.py:func` → `func(output, example)` returns float, bool or (score, reason) |
| `judge` | description of a good answer | `rubric`; needs `judge:` or `--judge` |
| `max_words` | - | `max` |
| `all` | - | `graders: [...]`, each with `weight`, and `gate: true` for hard requirements |

Model output is cleaned before grading: `<think>` blocks and wrapping code fences are removed.

Add your own grader with `@modelpick.graders.register_grader("name")` or the
`modelpick.graders` entry point.
