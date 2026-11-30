"""Provider presets. Every provider is reached through the analyzer's OpenAI-compatible client."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .core.analyzer import GEMINI_OPENAI_BASE, LLMConfig


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: Optional[str]
    key_env: Tuple[str, ...]
    vision_models: List[str] = field(default_factory=list)
    text_models: List[str] = field(default_factory=list)
    needs_key: bool = True
    cost_note: str = ""
    key_url: str = ""


PROVIDERS: Dict[str, Provider] = {
    "Gemini (Google AI Studio)": Provider(
        name="Gemini (Google AI Studio)",
        base_url=GEMINI_OPENAI_BASE,
        key_env=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        vision_models=["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite"],
        text_models=["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"],
        cost_note="Free tier with rate limits for the Flash-Lite models; free-tier content may be used by Google "
                  "to improve its products. Paid tier is billed per token.",
        key_url="https://aistudio.google.com/apikey",
    ),
    "DeepSeek": Provider(
        name="DeepSeek",
        base_url="https://api.deepseek.com",
        key_env=("DEEPSEEK_API_KEY",),
        vision_models=["deepseek-flash"],
        text_models=["deepseek-flash", "deepseek-v4-pro"],
        cost_note="Paid, prepaid balance; billed per token (off-peak hours are half price). No free tier.",
        key_url="https://platform.deepseek.com/api_keys",
    ),
    "OpenRouter": Provider(
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        key_env=("OPENROUTER_API_KEY",),
        vision_models=["google/gemini-3.1-flash-lite", "google/gemma-4-31b-it:free", "qwen/qwen3-vl-8b-instruct"],
        text_models=["deepseek/deepseek-v4.1-flash", "deepseek/deepseek-v4-pro", "google/gemma-4-31b-it:free"],
        cost_note="Pay-per-token for paid models. Model IDs ending in ':free' cost nothing but are limited to "
                  "20 requests/min and 50 requests/day (1000/day after buying at least 10 credits).",
        key_url="https://openrouter.ai/settings/keys",
    ),
    "Ollama (local)": Provider(
        name="Ollama (local)",
        base_url="http://localhost:11434/v1",
        key_env=(),
        vision_models=["qwen2.5vl:7b", "gemma3:12b", "llava:13b"],
        text_models=["qwen3:14b", "llama3.1:8b", "gemma3:12b"],
        needs_key=False,
        cost_note="Runs on your own hardware: no API cost, no data leaves your machine. Needs enough RAM/VRAM "
                  "for the chosen model.",
        key_url="https://ollama.com/download",
    ),
    "Custom OpenAI-compatible": Provider(
        name="Custom OpenAI-compatible",
        base_url=None,
        key_env=("OPENAI_API_KEY",),
        cost_note="Any OpenAI-compatible endpoint (OpenAI, LM Studio, vLLM, Groq, Together, ...). Costs depend "
                  "on that provider.",
    ),
}

VISION_PROVIDERS = [k for k, p in PROVIDERS.items() if p.vision_models or p.base_url is None]
TEXT_PROVIDERS = [k for k, p in PROVIDERS.items() if p.text_models or p.base_url is None]


def env_key(provider: Provider) -> Optional[str]:
    for name in provider.key_env:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def build_config(role: str, provider_name: str, model: str, *, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, max_tokens: int = 4096, timeout: float = 180.0) -> LLMConfig:
    """Resolve a provider choice into the analyzer's LLMConfig. A key typed in the UI wins over the environment."""
    provider = PROVIDERS[provider_name]
    base = (base_url or "").strip() or provider.base_url
    key = (api_key or "").strip() or env_key(provider)
    if not provider.needs_key and not key:
        key = "ollama"
    return LLMConfig(role=role, model=model.strip(), api_base=base, api_key=key, provider="openai",
                     max_tokens=max_tokens, timeout=timeout)
