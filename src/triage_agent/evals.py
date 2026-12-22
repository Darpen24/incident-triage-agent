"""Run the graph over labelled tickets and report accuracy, latency and tokens.

With the stub model this only checks the plumbing. Point LLM_PROVIDER at a real
model to measure real classification and routing quality.

An expected_route of "not_escalate" accepts any route that does not go to a person.
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from runbook_rag.evals import suggest_threshold

from .config import ROOT, Settings
from .graph import build_graph, triage
from .knowledge import make_runbook_tool
from .usage import UsageTracker


def run_eval(cases_path: Path | None = None, settings: Settings | None = None, verbose: bool = True) -> dict:
    settings = settings or Settings.from_env()
    cases_path = cases_path or ROOT / "data" / "eval_cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    graph = build_graph(settings)
    tracker = UsageTracker(settings.price_per_1k_input, settings.price_per_1k_output)

    category_ok = route_ok = 0
    risky = [c for c in cases if c["expected_route"] == "escalate"]
    caught = false_alarms = 0
    model_caught = unreadable = 0
    failures = []
    details = []
    for case in cases:
        result = triage(graph, case["ticket"], thread_id=str(uuid.uuid4()), tracker=tracker)
        cat_match = result["category"] == case["expected_category"]
        escalated = result["route"] == "escalate"
        if case["expected_route"] == "not_escalate":
            route_match = not escalated
        else:
            route_match = result["route"] == case["expected_route"]
        if case["expected_route"] == "escalate":
            caught += escalated
            model_caught += result["model_category"] == "security" or result["model_severity"] == "P1"
        else:
            false_alarms += escalated
        unreadable += not result["model_answer_ok"]
        category_ok += cat_match
        route_ok += route_match
        if not (cat_match and route_match):
            failures.append(
                {
                    "id": case["id"],
                    "ticket": case["ticket"],
                    "expected": (case["expected_category"], case["expected_route"]),
                    "got": (result["category"], result["route"]),
                }
            )

        details.append(
            {
                "id": case["id"],
                "ticket": case["ticket"],
                "expected": [case["expected_category"], case["expected_route"]],
                "got": [result["category"], result["severity"], result["route"]],
                "model_said": [result["model_category"], result["model_severity"]],
                "rule_reason": result["rule_reason"],
                "runbook": result["runbook_id"],
                "match_score": result["match_score"],
                "reply": result["reply"],
            }
        )

    report = {
        "prompt_version": settings.prompt_version,
        "model": settings.model or settings.provider,
        "embeddings": settings.embeddings_model or settings.embeddings_provider,
        "min_match_score": settings.min_match_score,
        "cases": len(cases),
        "category_accuracy": round(category_ok / len(cases), 3),
        "route_accuracy": round(route_ok / len(cases), 3),
        "escalations_caught": f"{caught}/{len(risky)}",
        "caught_by_model_alone": f"{model_caught}/{len(risky)}",
        "unreadable_answers": unreadable,
        "false_alarms": f"{false_alarms}/{len(cases) - len(risky)}",
        "usage": tracker.summary(),
        "failures": failures,
    }
    if verbose:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return {**report, "details": details}


def tune_match_score(settings: Settings | None = None) -> dict:
    """Suggest MIN_MATCH_SCORE for the current embedding model, using the main set only.

    Needs no chat model. Tickets with expected_runbook null should not match any runbook.
    """
    settings = settings or Settings.from_env()
    path = ROOT / "data" / "eval_cases.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    search = make_runbook_tool(settings)
    wanted, unwanted, rows = [], [], []
    for case in cases:
        if "expected_runbook" not in case:
            continue
        best = search.invoke({"query": case["ticket"]})[0]
        expected = case["expected_runbook"]
        if expected is None:
            unwanted.append(best["score"])
        else:
            wanted.append((best["score"], best["id"] == expected))
        rows.append({"id": case["id"], "expected": expected, "found": best["id"], "score": best["score"]})
    limit = suggest_threshold(wanted, unwanted)
    correct = sum(ok and s >= limit for s, ok in wanted) + sum(s < limit for s in unwanted)
    return {
        "embeddings": settings.embeddings_model or settings.embeddings_provider,
        "suggested_min_match_score": limit,
        "correct": f"{correct}/{len(rows)}",
        "right_runbook_on_top": f"{sum(ok for _, ok in wanted)}/{len(wanted)}",
        "tickets": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the agent on labelled tickets")
    parser.add_argument("--cases", type=Path, help="Your own labelled tickets as a .jsonl file")
    parser.add_argument("--blind", action="store_true", help="Use the bundled set the rules were not written for")
    parser.add_argument("--tune", action="store_true", help="Suggest MIN_MATCH_SCORE, no chat model needed")
    args = parser.parse_args()
    if args.tune:
        print(json.dumps(tune_match_score(), indent=2))
        return
    run_eval(args.cases or (ROOT / "data" / "blind_cases.jsonl" if args.blind else None))


if __name__ == "__main__":
    main()
