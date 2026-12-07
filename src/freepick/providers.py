"""Provider registry and API-key resolution.

Every provider is treated as an OpenAI-compatible endpoint. Built-ins cover the
popular free tiers; anything else (Ollama, vLLM, LM Studio, a company gateway)
can be added as a custom provider in freepick.yaml.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Models whose ids match this are not chat models (embeddings, speech, safety...).
NON_CHAT = re.compile(
    r"embed|rerank|whisper|tts|speech|transcri|moderation|guard|safety|"
    r"ocr|image-gen|dall-e|stable-diffusion|flux|clip|retriev|reward|parse",
    re.IGNORECASE,
)


def _openrouter_free(model: dict[str, Any]) -> bool:
    mid = model.get("id", "")
    if mid.endswith(":free"):
        return True
    pricing = model.get("pricing") or {}
    try:
        return float(pricing.get("prompt", 1)) == 0 and float(pricing.get("completion", 1)) == 0
    except (TypeError, ValueError):
        return False


def _all_free(model: dict[str, Any]) -> bool:  # provider's free tier covers every chat model
    return True


@dataclass
class ProviderSpec:
    name: str
    base_url: str
    env_keys: tuple[str, ...] = ()
    rpm: int = 20  # default pacing, per key
    is_free: Callable[[dict], bool] = _all_free
    headers: dict[str, str] = field(default_factory=dict)
    strip_model_prefix: str = ""  # e.g. Gemini lists "models/gemini-x"


BUILTIN: dict[str, ProviderSpec] = {
    "openrouter": ProviderSpec(
        "openrouter",
        "https://openrouter.ai/api/v1",
        ("OPENROUTER_API_KEY", "FREEPICK_OPENROUTER_KEYS"),
        rpm=20,
        is_free=_openrouter_free,
        headers={"HTTP-Referer": "https://github.com/suhasm1990/freepick", "X-Title": "freepick"},
    ),
    "nvidia": ProviderSpec(
        "nvidia",
        "https://integrate.api.nvidia.com/v1",
        ("NVIDIA_API_KEY", "NIM_API_KEY", "FREEPICK_NVIDIA_KEYS"),
        rpm=40,
    ),
    "groq": ProviderSpec("groq", "https://api.groq.com/openai/v1", ("GROQ_API_KEY", "FREEPICK_GROQ_KEYS"), rpm=30),
    "cerebras": ProviderSpec(
        "cerebras", "https://api.cerebras.ai/v1", ("CEREBRAS_API_KEY", "FREEPICK_CEREBRAS_KEYS"), rpm=30
    ),
    "mistral": ProviderSpec(
        "mistral", "https://api.mistral.ai/v1", ("MISTRAL_API_KEY", "FREEPICK_MISTRAL_KEYS"), rpm=20
    ),
    "gemini": ProviderSpec(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY", "FREEPICK_GEMINI_KEYS"),
        rpm=10,
        strip_model_prefix="models/",
    ),
}


def register_provider(spec: ProviderSpec) -> ProviderSpec:
    """Add or override a built-in provider. Packages can also expose a ProviderSpec
    through the `freepick.providers` entry-point group."""
    BUILTIN[spec.name] = spec
    return spec


_PLUGINS_LOADED = False


def _load_plugins() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    _PLUGINS_LOADED = True
    from importlib.metadata import entry_points

    for ep in entry_points(group="freepick.providers"):
        obj = ep.load()
        spec = obj() if callable(obj) and not isinstance(obj, ProviderSpec) else obj
        BUILTIN.setdefault(spec.name, spec)


@dataclass
class Provider:
    spec: ProviderSpec
    keys: list[str]
    key_env: str | None = None  # which env var the keys came from (never persist the key itself)

    @property
    def name(self) -> str:
        return self.spec.name


def _split_keys(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [k.strip() for k in re.split(r"[,\s]+", raw) if k.strip()]


def _expand(value: Any) -> Any:
    """Expand ${ENV_VAR} inside config strings."""
    if isinstance(value, str):
        return re.sub(r"\$\{([A-Za-z0-9_]+)\}", lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load freepick.yaml (optional). Looks in CWD when path is None."""
    candidates = [Path(path)] if path else [Path("freepick.yaml"), Path("freepick.yml")]
    for p in candidates:
        if p.exists():
            return _expand(yaml.safe_load(p.read_text()) or {})
    if path:
        raise FileNotFoundError(path)
    return {}


def resolve_providers(config: dict[str, Any] | None = None, only: list[str] | None = None) -> list[Provider]:
    """Return providers that have at least one usable key.

    Keys come from freepick.yaml (`providers.<name>.keys`) or the env vars in
    the provider spec. Comma-separated env values give multiple keys, which are
    rotated when one hits a rate limit.
    """
    _load_plugins()
    config = config or {}
    pconf: dict[str, Any] = config.get("providers") or {}
    out: list[Provider] = []

    from dataclasses import replace

    specs = {k: replace(v) for k, v in BUILTIN.items()}  # copies: config tweaks never leak
    for custom in config.get("custom_providers") or []:
        spec = ProviderSpec(
            name=custom["name"],
            base_url=custom["base_url"].rstrip("/"),
            env_keys=tuple(custom.get("env_keys", [])),
            rpm=int(custom.get("rpm", 60)),
            headers=custom.get("headers", {}),
        )
        if custom.get("free_only_suffix"):
            suffix = custom["free_only_suffix"]
            spec.is_free = lambda m, s=suffix: m.get("id", "").endswith(s)
        specs[spec.name] = spec
        if "keys" in custom:
            pconf.setdefault(spec.name, {})["keys"] = custom["keys"]

    for name, spec in specs.items():
        if only and name not in only:
            continue
        entry = pconf.get(name) or {}
        if entry.get("enabled") is False:
            continue
        if "rpm" in entry:
            spec.rpm = int(entry["rpm"])
        keys = [k for k in (entry.get("keys") or []) if k]
        key_env = None
        if not keys:
            for env in spec.env_keys:
                keys = _split_keys(os.environ.get(env))
                if keys:
                    key_env = env
                    break
        if keys:
            out.append(Provider(spec=spec, keys=keys, key_env=key_env))
    return out


def mask(key: str) -> str:
    return key[:4] + "…" + key[-4:] if len(key) > 10 else "…"
