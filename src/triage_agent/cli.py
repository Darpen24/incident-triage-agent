from __future__ import annotations

import argparse

from .config import Settings
from .graph import build_graph, triage
from .usage import UsageTracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage an IT ticket")
    parser.add_argument("ticket", help="Ticket text")
    parser.add_argument("--thread", default="cli", help="Thread id for this invocation; state is in memory only")
    args = parser.parse_args()

    settings = Settings.from_env()
    tracker = UsageTracker(settings.price_per_1k_input, settings.price_per_1k_output)
    result = triage(build_graph(settings), args.ticket, thread_id=args.thread, tracker=tracker)

    print(f"category: {result['category']}  severity: {result['severity']}  route: {result['route']}")
    print(f"runbook:  {result.get('runbook_id')} (score {result.get('match_score')})")
    print("\n" + result["reply"])
    print("\nusage:", tracker.summary())


if __name__ == "__main__":
    main()
