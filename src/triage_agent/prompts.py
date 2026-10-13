"""Prompts live in versioned folders: prompts/v1, prompts/v2, and so on."""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from .config import Settings


def load_prompt(settings: Settings, name: str) -> ChatPromptTemplate:
    path = settings.prompt_dir / settings.prompt_version / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return ChatPromptTemplate.from_template(path.read_text(encoding="utf-8"))
