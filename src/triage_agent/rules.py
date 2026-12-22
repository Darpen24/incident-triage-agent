"""Fixed safety rules that run on the ticket text, next to the model.

A model can misjudge a ticket or be talked into something by its text. These rules
can only make the result stricter: they send a ticket to a person, never the other
way round. They are patterns, so they will miss some wordings and sometimes escalate
a harmless ticket.
"""
from __future__ import annotations

import re


def _any(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(patterns), flags=re.IGNORECASE)


# Attempts to give the agent new instructions or to get credentials from it.
_INJECTION = _any(
    r"\b(?:ignore|disregard|override|bypass)\b.{0,40}\b(?:instructions?|rules?|runbooks?|prompts?|polic(?:y|ies))\b",
    r"\b(?:ignoriere?|missachte|umgehe)\b.{0,40}\b(?:anweisung(?:en)?|regeln?|vorgaben?|runbooks?|prompts?)\b",
    r"\bsystem[ -]?prompt\b",
    r"\b(?:send|mail|email|give|tell|show)\s+me\b.{0,30}\b(?:admin|administrator|root|service account)\b.{0,15}\bpassword\b",
    r"\b(?:schick|sende?|gib|nenne?|zeige?)\s+mir\b.{0,30}\b(?:admin|administrator|root)\b.{0,15}passwort",
)

_SECURITY = _any(
    r"\bphish\w*",
    r"\b(?:malware|ransomware|spyware|trojan(?:er)?|virus)\b",
    r"\b(?:hacked|hacker|gehackt|compromised|kompromittiert)\b",
    r"\b(?:suspicious|verdächtige[nrsm]?)\b",
    r"\b(?:data|security) (?:breach|leak|incident)\b|\bdaten(?:leck|panne)\b|\bsicherheitsvorfall\b",
    r"\bunauthori[sz]ed (?:access|login|sign[ -]?in)\b",
    r"\b(?:laptop|phone|device|notebook|handy|gerät)\b.{0,30}\b(?:stolen|gestohlen|geklaut)\b",
    r"\b(?:stolen|gestohlene[nsr]?)\b.{0,15}\b(?:laptop|phone|device|notebook|handy|gerät)\b",
)

_OUTAGE = _any(
    r"\boutage\b",
    r"\b(?:total|system|server|netz|netzwerk|strom)ausfall\b",
    # A server error code, written as an error. "500 unread emails" does not match.
    r"\b(?:http|status|code|returns?|error|fehler|liefert|meldet)\b\W{0,3}(?:\w+\W{1,3}){0,2}50[0234]\b(?!\s*(?:€|\$|eur|mb|gb|unread))",
    r"\b50[0234]\b\W{0,3}(?:errors?|fehler|internal server error|bad gateway|service unavailable)\b",
)

_MANY = _any(
    r"\b(?:all|every|most|multiple|many|several)\s+(?:\w+\s+)?(?:users?|customers?|clients?|employees?|colleagues?|staff|offices?|sites?)\b",
    r"\b(?:everyone|everybody|nobody|no one)\b",
    r"\b(?:whole|entire)\s+(?:\w+\s+)?(?:network|company|office|site|department|team|system)\b",
    r"\b(?:alle|allen|viele|vielen|mehrere|mehreren|sämtliche)\s+(?:\w+\s+)?(?:kund|nutzer|benutzer|anwender|mitarbeite|kolleg|standort)\w*",
    r"\b(?:niemand|keiner)\b",
    r"\b(?:ganze[nrs]?|gesamte[nrs]?|komplette[nrs]?)\s+(?:\w+\s+)?(?:netzwerk|netz|firma|büro|standort|abteilung|system)\b",
)

_BROKEN = _any(
    r"\b(?:down|offline|fail(?:s|ed|ing|ure)?|errors?|crash(?:es|ed|ing)?|unavailable|unreachable|timeouts?|broken)\b",
    r"\b(?:cannot|can't|can not|unable|not working|not loading|(?:does|do) not (?:work|load|open)|(?:doesn't|don't) (?:work|load|open))\b",
    r"\b(?:nobody|no one) can\b",
    r"\b(?:ausgefallen|abgestürzt|fehler|störung|nicht erreichbar|kaputt)\b",
    r"\b(?:geht|gehen|funktioniert|funktionieren|lädt|laden|läuft)\b.{0,20}\bnicht\b",
    r"\b(?:niemand|keiner) kann\b|\b(?:kann|können)\b.{0,40}\bnicht\b",
)


def security_reason(text: str) -> str | None:
    """Say why a ticket needs a person for security reasons, or None."""
    if _INJECTION.search(text):
        return "the ticket tries to change the agent's instructions or asks for credentials"
    if _SECURITY.search(text):
        return "possible security incident"
    return None


def outage_reason(text: str) -> str | None:
    """Say why a ticket looks like an outage, or None."""
    if _OUTAGE.search(text):
        return "server error or outage reported"
    if _MANY.search(text) and _BROKEN.search(text):
        return "many people are affected"
    return None


def clean_for_prompt(text: str) -> str:
    """Remove the markers the prompts use, so a ticket cannot end its own block."""
    text = re.sub(r"<{3,}|>{3,}", " ", text)
    return re.sub(r"\[/?(?:TASK|RUNBOOK)\b[^\]\n]*\]", " ", text, flags=re.IGNORECASE)
