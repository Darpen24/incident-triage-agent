"""Settings read from environment variables."""
from __future__ import annotations

import os

from dotenv import load_dotenv
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "resources"


@dataclass
class Settings:
    provider: str = "stub"
    model: str | None = None
    base_url: str | None = None
    reasoning_effort: str | None = None
    # Ask the server for valid JSON when classifying. Not every provider supports it.
    json_mode: bool = False
    fallback_provider: str | None = None
    fallback_model: str | None = None
    fallback_base_url: str | None = None
    embeddings_provider: str = "hashing"
    embeddings_model: str | None = None
    embeddings_base_url: str | None = None
    prompt_version: str = "v2"
    # Depends on the embedding model. 0.09 fits the offline word hashing.
    min_match_score: float = 0.09
    price_per_1k_input: float = 0.0
    price_per_1k_output: float = 0.0
    runbook_dir: Path = field(default_factory=lambda: ROOT / "data" / "runbooks")
    prompt_dir: Path = field(default_factory=lambda: ROOT / "prompts")

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(Path.cwd() / ".env", override=False)
        return cls(
            runbook_dir=Path(os.getenv("RUNBOOK_DIR", str(ROOT / "data" / "runbooks"))),
            prompt_dir=Path(os.getenv("PROMPT_DIR", str(ROOT / "prompts"))),
            provider=os.getenv("LLM_PROVIDER", "stub"),
            model=os.getenv("LLM_MODEL"),
            base_url=os.getenv("LLM_BASE_URL") or None,
            reasoning_effort=os.getenv("LLM_REASONING_EFFORT") or None,
            json_mode=os.getenv("LLM_JSON_MODE", "").lower() in {"1", "true", "yes"},
            fallback_provider=os.getenv("FALLBACK_PROVIDER"),
            fallback_model=os.getenv("FALLBACK_MODEL"),
            fallback_base_url=os.getenv("FALLBACK_BASE_URL") or None,
            embeddings_provider=os.getenv("EMBEDDINGS_PROVIDER", "hashing"),
            embeddings_model=os.getenv("EMBEDDINGS_MODEL"),
            embeddings_base_url=os.getenv("EMBEDDINGS_BASE_URL") or None,
            prompt_version=os.getenv("PROMPT_VERSION", "v2"),
            min_match_score=float(os.getenv("MIN_MATCH_SCORE", "0.09")),
            price_per_1k_input=float(os.getenv("PRICE_PER_1K_INPUT", "0")),
            price_per_1k_output=float(os.getenv("PRICE_PER_1K_OUTPUT", "0")),
        )
