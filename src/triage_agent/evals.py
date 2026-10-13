"""Run the graph over labelled tickets and report accuracy, latency and tokens.

With the stub model this only checks the plumbing. Point LLM_PROVIDER at a real
model to measure real classification and routing quality.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from .config import ROOT, Settings
from .graph import build_graph, triage
from .usage import UsageTracker


def run_eval(cases_path: Path | None = None, settings: Settings | None = None, verbose: bool = True) -> dict:
    settings = settings or Settings.from_env()
    cases_path = cases_path or ROOT / "data" / "eval_cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    graph = build_graph(settings)
    tracker = UsageTracker(settings.price_per_1k_input, settings.price_per_1k_output)

    category_ok = route_ok = 0
    failures = []
    for case in cases:
        result = triage(graph, case["ticket"], thread_id=str(uuid.uuid4()), tracker=tracker)
        cat_match = result["category"] == case["expected_category"]
        route_match = result["route"] == case["expected_route"]
        category_ok += cat_match
        route_ok += route_match
        if not (cat_match and route_match):
            failures.append(
                {
                    "id": case["id"],
                    "expected": (case["expected_category"], case["expected_route"]),
                    "got": (result["category"], result["route"]),
                }
            )

    report = {
        "prompt_version": settings.prompt_version,
        "provider": settings.provider,
        "cases": len(cases),
        "category_accuracy": round(category_ok / len(cases), 3),
        "route_accuracy": round(route_ok / len(cases), 3),
        "usage": tracker.summary(),
        "failures": failures,
    }
    if verbose:
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_eval()
