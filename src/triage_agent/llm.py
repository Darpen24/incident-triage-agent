"""One place that decides which model is used.

The graph only sees a LangChain Runnable, so swapping providers or adding a
fallback never touches the graph code.
"""
from __future__ import annotations

from langchain_core.runnables import Runnable

from .config import Settings
from .stub import RuleBasedStubModel


def _build_one(provider: str, model: str | None) -> Runnable:
    provider = provider.lower()
    if provider == "stub":
        return RuleBasedStubModel()
    if not model:
        raise ValueError(f"Set LLM_MODEL (or FALLBACK_MODEL) for provider '{provider}'.")
    # Needs the matching package, for example langchain-openai or langchain-anthropic.
    from langchain.chat_models import init_chat_model

    return init_chat_model(model, model_provider=provider, temperature=0)


def build_llm(settings: Settings) -> Runnable:
    primary = _build_one(settings.provider, settings.model)
    if settings.fallback_provider:
        fallback = _build_one(settings.fallback_provider, settings.fallback_model)
        return primary.with_fallbacks([fallback])
    return primary
