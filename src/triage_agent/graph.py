"""The LangGraph workflow.

classify -> lookup -> (policy routing)
    security ticket             -> escalate
    P1 severity                 -> escalate
    unreadable model answer     -> escalate
    vague ticket / weak match   -> ask_info
    otherwise                   -> draft -> review -> finish
                                   review can loop back to draft once, then escalates
"""
from __future__ import annotations

import re
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from runbook_rag.answer import strip_thinking

from .config import Settings
from .knowledge import make_runbook_tool
from .llm import build_llm
from .prompts import load_prompt
from .rules import clean_for_prompt, outage_reason, security_reason
from .schemas import Classification
from .state import TriageState
from .usage import UsageTracker

MAX_DRAFT_ATTEMPTS = 2

ASK_INFO_REPLY = (
    "Thanks for your message. To help you quickly we need a bit more detail:\n"
    "1. What exactly happens, and which error message do you see?\n"
    "2. Which device and application are involved?\n"
    "3. Since when does it happen?"
)

ASK_INFO_REPLY_DE = (
    "Danke für Ihre Nachricht. Damit wir schnell helfen können, brauchen wir noch ein paar Angaben:\n"
    "1. Was genau passiert, und welche Fehlermeldung sehen Sie?\n"
    "2. Welches Gerät und welche Anwendung sind betroffen?\n"
    "3. Seit wann tritt das Problem auf?"
)

GERMAN_WORDS = {
    "ich", "ist", "nicht", "und", "der", "die", "das", "mein", "meine", "mir", "bitte", "es", "ein", "eine",
    "kann", "habe", "wir", "seit", "geht", "mit", "auf", "bei", "beim",
}


def looks_german(text: str) -> bool:
    """A small word check that is enough to pick between two fixed replies."""
    return len(GERMAN_WORDS & set(re.findall(r"[^\W_]+", text.lower()))) >= 2


def build_graph(settings: Settings | None = None, llm=None):
    settings = settings or Settings.from_env()
    llm = llm or build_llm(settings)

    parser = PydanticOutputParser(pydantic_object=Classification)
    classify_prompt = load_prompt(settings, "classify").partial(
        format_instructions=parser.get_format_instructions()
    )
    classify_llm = llm.bind(response_format={"type": "json_object"}) if settings.json_mode else llm
    classify_chain = classify_prompt | classify_llm | StrOutputParser() | strip_thinking | parser
    draft_chain = load_prompt(settings, "draft") | llm | StrOutputParser() | strip_thinking
    runbook_tool = make_runbook_tool(settings)

    def ticket_text(state: TriageState) -> str:
        return "\n".join(state["messages"])

    def classify(state: TriageState) -> dict:
        text = ticket_text(state)
        try:
            result = classify_chain.invoke({"ticket": clean_for_prompt(text)})
            answer_ok = True
        except OutputParserException:
            # Never guess when the model's answer cannot be read. A person looks at the ticket.
            result = Classification(category="other", severity="P2", needs_info=False)
            answer_ok = False
        category, severity = result.category, result.severity
        # The rules can only make the model's answer stricter.
        security, outage = security_reason(text), outage_reason(text)
        if security:
            category = "security"
        if outage:
            severity = "P1"
        if category == "security" and severity == "P3":
            severity = "P2"
        return {
            "category": category,
            "severity": severity,
            "needs_info": result.needs_info,
            "rule_reason": security or outage or (None if answer_ok else "the AI answer could not be read"),
            "model_category": result.category if answer_ok else None,
            "model_severity": result.severity if answer_ok else None,
            "model_answer_ok": answer_ok,
            "attempts": 0,
            "draft": None,
        }

    def lookup(state: TriageState) -> dict:
        matches = runbook_tool.invoke({"query": ticket_text(state)})
        best = matches[0] if matches else None
        if best and best["score"] >= settings.min_match_score:
            return {"runbook_id": best["id"], "runbook_text": best["text"], "match_score": best["score"]}
        return {"runbook_id": None, "runbook_text": None, "match_score": best["score"] if best else 0.0}

    def route_ticket(state: TriageState) -> Literal["escalate", "ask_info", "draft"]:
        if not state["model_answer_ok"] or state["category"] == "security" or state["severity"] == "P1":
            return "escalate"
        if state["needs_info"] or not state.get("runbook_id"):
            return "ask_info"
        return "draft"

    def draft(state: TriageState) -> dict:
        text = draft_chain.invoke(
            {
                "category": state["category"],
                "runbook_id": state["runbook_id"],
                "runbook_text": state["runbook_text"],
                "ticket": clean_for_prompt(ticket_text(state)),
            }
        )
        return {"draft": text, "attempts": state.get("attempts", 0) + 1}

    def review(state: TriageState) -> Literal["finish", "draft", "escalate"]:
        # Guardrail: a reply must point to the runbook it is based on.
        if state["draft"] and state["runbook_id"] in state["draft"]:
            return "finish"
        if state.get("attempts", 0) < MAX_DRAFT_ATTEMPTS:
            return "draft"
        return "escalate"

    def finish(state: TriageState) -> dict:
        return {"route": "auto_reply", "reply": state["draft"]}

    def escalate(state: TriageState) -> dict:
        reason = f" Reason: {state['rule_reason']}." if state.get("rule_reason") else ""
        return {
            "route": "escalate",
            "reply": (
                f"Human escalation required (severity {state['severity']}, "
                f"category {state['category']}).{reason} Forward this case to the on-call engineer for review."
            ),
        }

    def ask_info(state: TriageState) -> dict:
        reply = ASK_INFO_REPLY_DE if looks_german(ticket_text(state)) else ASK_INFO_REPLY
        return {"route": "ask_info", "reply": reply}

    workflow = StateGraph(TriageState)
    workflow.add_node("classify", classify)
    workflow.add_node("lookup", lookup)
    workflow.add_node("draft", draft)
    workflow.add_node("finish", finish)
    workflow.add_node("escalate", escalate)
    workflow.add_node("ask_info", ask_info)

    workflow.add_edge(START, "classify")
    workflow.add_edge("classify", "lookup")
    workflow.add_conditional_edges("lookup", route_ticket)
    workflow.add_conditional_edges("draft", review)
    workflow.add_edge("finish", END)
    workflow.add_edge("escalate", END)
    workflow.add_edge("ask_info", END)

    # The checkpointer keeps state per thread_id, so follow up messages continue the same case.
    return workflow.compile(checkpointer=InMemorySaver())


def triage(graph, ticket: str, thread_id: str = "default", tracker: UsageTracker | None = None) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    if tracker:
        config["callbacks"] = [tracker]
    return graph.invoke({"messages": [ticket]}, config=config)
