"""Runbook search exposed as a LangChain tool. The search itself comes from runbook-rag."""
from __future__ import annotations

from langchain_core.tools import BaseTool, tool
from runbook_rag.embeddings import build_embeddings
from runbook_rag.search import DocumentSearch

from .config import Settings


def make_runbook_tool(settings: Settings) -> BaseTool:
    embeddings = build_embeddings(
        settings.embeddings_provider, settings.embeddings_model, settings.embeddings_base_url
    )
    search = DocumentSearch(settings.runbook_dir, embeddings)

    @tool
    def search_runbooks(query: str) -> list[dict]:
        """Search the runbooks. Returns matches with id, title, text and a similarity score."""
        return [
            {"id": m.source.removesuffix(".md"), "title": m.title, "text": m.text, "score": round(m.score, 3)}
            for m in search.search(query)
        ]

    return search_runbooks
