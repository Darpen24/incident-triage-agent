"""Score live models with one command and save every answer.

1. Compare the embedding models on the main set and tune the match score there.
2. Run the chat model on the main set.
3. Run it on the blind set with exactly the same settings.

The blind sets are never used to choose a model or a threshold.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from runbook_rag import config as rag_config
from runbook_rag.evals import run_eval as run_search_eval
from runbook_rag.ingest import build_index

from .config import ROOT, Settings
from .evals import run_eval, tune_match_score

OLLAMA = "http://localhost:11434/v1/"


def check_server(base_url: str, models: list[str], key: str) -> None:
    """Stop early with a clear message when the server or a model is missing."""
    request = urllib.request.Request(base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            available = {m["id"].removesuffix(":latest") for m in json.load(response)["data"] or []}
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"Cannot reach {base_url}. Is Ollama running? ({error})") from error
    missing = [m for m in models if m.removesuffix(":latest") not in available]
    if missing:
        raise SystemExit("Missing models. Run:\n" + "\n".join(f"  ollama pull {m}" for m in missing))


def score_search(model: str, base_url: str) -> dict:
    """Tune on the runbook-rag main questions, then score its blind questions unchanged."""
    with tempfile.TemporaryDirectory() as folder:
        settings = rag_config.Settings(
            embeddings_provider="openai", embeddings_model=model, embeddings_base_url=base_url, index_dir=Path(folder)
        )
        build_index(settings)
        first = run_search_eval(settings, verbose=False)
        settings.min_similarity = first["suggested_min_similarity"]
        main = run_search_eval(settings, verbose=False)
        blind = run_search_eval(settings, rag_config.ROOT / "data" / "blind_questions.jsonl", verbose=False)
    return {"main": main, "blind": blind}


def _share(text: str) -> float:
    done, total = text.split("/")
    return int(done) / int(total)


def _table(reports: dict[str, dict]) -> list[str]:
    names = [
        ("Risky tickets sent to a person", "escalations_caught"),
        ("Caught by the AI model alone", "caught_by_model_alone"),
        ("Ordinary tickets escalated by mistake", "false_alarms"),
        ("Route accuracy", "route_accuracy"),
        ("Category accuracy", "category_accuracy"),
        ("Unreadable AI answers", "unreadable_answers"),
    ]
    lines = ["| Metric | Main set | Blind set |", "|---|---|---|"]
    lines += [f"| {label} | {reports['main'][key]} | {reports['blind'][key]} |" for label, key in names]
    latency = [r["usage"]["avg_latency_s"] for r in (reports["main"], reports["blind"])]
    return lines + [f"| Average seconds per AI call | {latency[0]:.1f} | {latency[1]:.1f} |"]


def to_markdown(result: dict) -> str:
    lines = [
        "# Live model results",
        "",
        f"Run on {result['date']} on {result['machine']}. Chat model `{result['chat_model']}`, "
        f"embedding model `{result['chosen_embeddings']}`, match score {result['min_match_score']}. One run, "
        "made-up tickets.",
        "",
        "## Triage",
        "",
        *_table(result["triage"]),
        "",
        "## Misses",
        "",
    ]
    for name, report in result["triage"].items():
        for miss in report["failures"]:
            expected, got = " / ".join(miss["expected"]), " / ".join(miss["got"])
            lines.append(f"- **{name} {miss['id']}:** {miss['ticket']} Expected {expected}, got {got}.")
    if lines[-1] == "":
        lines.append("None.")
    lines += [
        "",
        "## Embedding models",
        "",
        "| Model | Runbooks right (main) | Match score | Search top 3, main | Search top 3, blind | Wrongly refused, blind "
        "| Out of scope refused, blind |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, scores in result["embeddings"].items():
        tune, main, blind = scores["triage"], scores["search"]["main"], scores["search"]["blind"]
        lines.append(
            f"| {model} | {tune['correct']} | {tune['suggested_min_match_score']} | {main['hit_rate@3']} "
            f"| {blind['hit_rate@3']} | {blind['answerable_refused']} | {blind['out_of_scope_refused']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    load_dotenv(Path.cwd() / ".env", override=False)
    parser = argparse.ArgumentParser(description="Score live models on the main and blind sets")
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL") or OLLAMA)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--embeddings", nargs="+", default=["nomic-embed-text", "qwen3-embedding:0.6b"])
    parser.add_argument("--reasoning-effort", default="none", help="none is fastest. Use default to leave it unset")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    key = os.getenv("LLM_API_KEY") or "ollama"
    os.environ.setdefault("EMBEDDINGS_API_KEY", key)
    check_server(args.base_url, [args.model, *args.embeddings], key)
    base = Settings(
        provider="openai",
        model=args.model,
        base_url=args.base_url,
        reasoning_effort=None if args.reasoning_effort == "default" else args.reasoning_effort,
        json_mode=True,
        embeddings_provider="openai",
        embeddings_base_url=args.base_url,
    )

    embeddings = {}
    for model in args.embeddings:
        print(f"Testing embeddings: {model}", file=sys.stderr)
        embeddings[model] = {
            "triage": tune_match_score(replace(base, embeddings_model=model)),
            "search": score_search(model, args.base_url),
        }

    def main_set_score(model: str) -> float:
        scores = embeddings[model]
        return _share(scores["triage"]["correct"]) + scores["search"]["main"]["mrr"]

    # Main set only. The first model named wins a tie.
    chosen = max(args.embeddings, key=main_set_score)
    limit = embeddings[chosen]["triage"]["suggested_min_match_score"]
    settings = replace(base, embeddings_model=chosen, min_match_score=limit)

    triage = {}
    for name, file in (("main", "eval_cases.jsonl"), ("blind", "blind_cases.jsonl")):
        print(f"Running {args.model} on the {name} set. This can take several minutes", file=sys.stderr)
        triage[name] = run_eval(ROOT / "data" / file, settings, verbose=False)

    now = datetime.now()
    result = {
        "date": now.strftime("%Y-%m-%d"),
        "machine": f"{platform.system()} {platform.machine()}",
        "chat_model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "chosen_embeddings": chosen,
        "min_match_score": limit,
        "triage": triage,
        "embeddings": embeddings,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"live-{now:%Y%m%d-%H%M}"
    path.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    report = to_markdown(result)
    path.with_suffix(".md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved {path}.md and {path}.json", file=sys.stderr)


if __name__ == "__main__":
    main()
