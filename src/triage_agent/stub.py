"""A small rule-based chat model so the whole graph runs offline.

It is NOT a language model. It exists so tests, demos and CI do not need an API
key. Switch LLM_PROVIDER to a real provider to measure real behaviour.
"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

CATEGORY_WORDS = {
    "access": ["password", "login", "log in", "locked", "account", "mfa", "authenticator", "sign in",
               "passwort", "anmelden", "anmeldung", "gesperrt", "konto"],
    "network": ["vpn", "wifi", "wi-fi", "network", "internet", "connection", "netzwerk", "netz ", "verbindung"],
    "email": ["outlook", "mailbox", "email", "e-mail", "calendar", "exchange", "postfach", "kalender"],
    "hardware": ["printer", "laptop", "screen", "keyboard", "monitor", "docking", "drucker", "bildschirm", "tastatur"],
    "software": ["install", "software", "teams", "excel", "crash", "update", "application", "api",
                 "installieren", "programm", "anwendung"],
}
P1_WORDS = ["is down for", "are down for"]
P2_WORDS = ["cannot", "can't", "unable", "blocked", "not working", "does not work", "won't",
            "kann nicht", "kann mich nicht", "geht nicht", "funktioniert nicht", "nicht mehr"]
VAGUE_WORDS = ["broken", "not working", "problem", "issue", "help", "kaputt", "hilfe", "geht nicht", "funktioniert nicht"]


def _ticket_text(prompt: str) -> str:
    match = re.search(r"<<<\n(.*?)\n>>>", prompt, flags=re.S)
    return (match.group(1) if match else prompt).lower()


def _classify(ticket: str) -> dict[str, Any]:
    best, best_hits = "other", 0
    for category, words in CATEGORY_WORDS.items():
        hits = sum(1 for w in words if w in ticket)
        if hits > best_hits:
            best, best_hits = category, hits
    if any(w in ticket for w in P1_WORDS):
        severity = "P1"
    elif any(w in ticket for w in P2_WORDS):
        severity = "P2"
    else:
        severity = "P3"
    needs_info = best == "other" and any(w in ticket for w in VAGUE_WORDS)
    return {"category": best, "severity": severity, "needs_info": needs_info}


def _draft(prompt: str) -> str:
    match = re.search(r"\[RUNBOOK (RB-\d+)\]\n(.*?)\n\[/RUNBOOK\]", prompt, flags=re.S)
    if not match:
        return "I could not find a runbook for this problem."
    runbook_id, text = match.group(1), match.group(2)
    steps = [line.strip() for line in text.splitlines() if re.match(r"^\d+\.", line.strip())]
    steps_text = "\n".join(steps[:4]) if steps else text[:300]
    return f"Hello, please try these steps:\n{steps_text}\nIf this does not help, reply and we will take a look. ({runbook_id})"


class RuleBasedStubModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "rule-based-stub"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = "\n".join(str(m.content) for m in messages)
        task = re.search(r"\[TASK:(\w+)\]", prompt)
        name = task.group(1) if task else ""
        if name == "classify":
            content = json.dumps(_classify(_ticket_text(prompt)))
        elif name == "draft":
            content = _draft(prompt)
        else:
            content = "stub"
        tokens_in, tokens_out = len(prompt.split()), len(content.split())
        message = AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "total_tokens": tokens_in + tokens_out,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])
