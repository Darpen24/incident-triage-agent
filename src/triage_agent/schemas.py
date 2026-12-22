from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Classification(BaseModel):
    """What the model must return for every ticket."""

    category: Literal["access", "network", "email", "hardware", "software", "security", "other"]
    severity: Literal["P1", "P2", "P3"] = Field(
        description="P1 many users or a whole service down, P2 one user blocked, P3 minor"
    )
    needs_info: bool = Field(
        default=False, description="True only if the ticket is too vague to act on"
    )
