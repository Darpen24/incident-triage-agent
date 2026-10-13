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
    fallback_provider: str | None = None
    fallback_model: str | None = None
    prompt_version: str = "v1"
    min_match_score: float = 0.3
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
            fallback_provider=os.getenv("FALLBACK_PROVIDER"),
            fallback_model=os.getenv("FALLBACK_MODEL"),
            prompt_version=os.getenv("PROMPT_VERSION", "v1"),
            min_match_score=float(os.getenv("MIN_MATCH_SCORE", "0.3")),
            price_per_1k_input=float(os.getenv("PRICE_PER_1K_INPUT", "0")),
            price_per_1k_output=float(os.getenv("PRICE_PER_1K_OUTPUT", "0")),
        )
