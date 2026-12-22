"""One place that decides which model is used.

The graph only sees a LangChain Runnable, so swapping providers or adding a
fallback never touches the graph code.
"""
from __future__ import annotations

import os

from langchain_core.runnables import Runnable

from .config import Settings
from .stub import RuleBasedStubModel


def _build_one(
    provider: str,
    model: str | None,
    base_url: str | None = None,
    reasoning_effort: str | None = None,
    key_name: str = "LLM_API_KEY",
) -> Runnable:
    provider = provider.lower()
    if provider == "stub":
        return RuleBasedStubModel()
    if not model:
        raise ValueError(f"Set LLM_MODEL (or FALLBACK_MODEL) for provider '{provider}'.")
    # Needs the matching package, for example langchain-openai or langchain-anthropic.
    from langchain.chat_models import init_chat_model

    options = {}
    if base_url:
        # Any server with an OpenAI-compatible API. Ollama ignores the key. OPENAI_API_KEY is
        # never sent there.
        options = {"base_url": base_url, "api_key": os.getenv(key_name) or "ollama"}
    if reasoning_effort:
        options["reasoning_effort"] = reasoning_effort
    return init_chat_model(model, model_provider=provider, temperature=0, **options)


def build_llm(settings: Settings) -> Runnable:
    primary = _build_one(settings.provider, settings.model, settings.base_url, settings.reasoning_effort)
    if settings.fallback_provider:
        fallback = _build_one(
            settings.fallback_provider,
            settings.fallback_model,
            settings.fallback_base_url,
            key_name="FALLBACK_API_KEY",
        )
        return primary.with_fallbacks([fallback])
    return primary
