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
    # What the model answered before the rules, kept for the evaluation.
    model_category: str | None
    model_severity: str | None
    # False when the model's answer was not usable, so a person has to look.
    model_answer_ok: bool
    # Why a fixed safety rule sent the ticket to a person, if one did.
    rule_reason: str | None
    reply: str
