"""Runbook search exposed as a LangChain tool.

Matching is a simple keyword overlap. The sibling project runbook-rag shows the
embedding based version.
"""
from __future__ import annotations

import re
from pathlib import Path

from langchain_core.tools import BaseTool, tool

STOPWORDS = {
    "the", "a", "an", "is", "are", "to", "of", "and", "or", "in", "on", "for", "my", "i", "it",
    "with", "not", "from", "this", "that", "have", "has", "can", "do", "does", "me", "we", "be",
    "der", "die", "das", "den", "dem", "ein", "eine", "einen", "einem", "einer", "ist", "sind", "und",
    "oder", "ich", "mich", "mir", "mein", "meine", "meinem", "meinen", "nicht", "mehr", "im", "zu", "zum",
    "zur", "von", "vom", "mit", "auf", "für", "es", "wir", "habe", "hat", "kann", "bitte", "seit", "beim",
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[^\W_]+", text.lower()) if t not in STOPWORDS and len(t) > 1}


def load_runbooks(runbook_dir: Path) -> list[dict]:
    runbooks = []
    for path in sorted(runbook_dir.glob("RB-*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        keywords = ""
        for line in text.splitlines():
            if line.lower().startswith("keywords:"):
                keywords = line.split(":", 1)[1]
        runbooks.append(
            {"id": path.stem, "title": title, "text": text, "tokens": _tokens(title + " " + keywords)}
        )
    return runbooks


def make_runbook_tool(runbook_dir: Path) -> BaseTool:
    runbooks = load_runbooks(runbook_dir)

    @tool
    def search_runbooks(query: str) -> list[dict]:
        """Search the runbooks. Returns matches with id, title, text and a score from 0 to 1."""
        query_tokens = _tokens(query)
        results = []
        for rb in runbooks:
            overlap = len(query_tokens & rb["tokens"])
            score = overlap / max(1, min(len(query_tokens), 4))
            results.append(
                {"id": rb["id"], "title": rb["title"], "text": rb["text"], "score": round(min(score, 1.0), 2)}
            )
        return sorted(results, key=lambda r: r["score"], reverse=True)[:3]

    return search_runbooks
