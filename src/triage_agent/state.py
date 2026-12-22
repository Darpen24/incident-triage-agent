from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class TriageState(TypedDict, total=False):
    # Every user message in the conversation. The reducer appends, so a follow up
    # message on the same thread adds to what the agent already knows.
    messages: Annotated[list[str], operator.add]
    category: str
    severity: str
    needs_info: bool
    runbook_id: str | None
    runbook_text: str | None
    match_score: float
    draft: str | None
    attempts: int
    route: str
    # Why a fixed safety rule sent the ticket to a person, if one did.
    rule_reason: str | None
    reply: str
