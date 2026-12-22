# Incident Triage Agent

[![CI](https://github.com/Darpen24/incident-triage-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Darpen24/incident-triage-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Stateful IT incident triage with LangGraph, policy routing and bounded draft review.

A reference implementation for IT service desks. It reads an incoming ticket, sorts it by category and severity, then does one of three things:

- **Drafts a reply** from the matching runbook and cites the runbook it used
- **Asks for details** when the ticket is too vague or no runbook fits
- **Escalates to a person** for outages, security tickets, drafts that fail their check and AI answers it cannot read

The routing rules are plain code, so you can read exactly when a ticket goes to a person. Fixed rules for outages, security and prompt injection run next to the AI model and can only make its answer stricter. The AI provider is a setting, and the evaluation can be pointed at any provider LangChain supports.

**Status:** runs offline on made-up tickets with a rule-based stand-in for the AI model. It has not been deployed for a client or tested with a live AI model yet. See [known gaps](#known-gaps) and the [design notes](docs/design-notes.md).

## Quick start

Requires Python 3.10 or newer; Python 3.12 was used for local validation. Clone this repository, then:

```bash
git clone https://github.com/Darpen24/incident-triage-agent.git
cd incident-triage-agent
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell (use this instead)
# .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m triage_agent "My VPN will not connect from home"
python -m triage_agent.evals
python -m pytest -q
```

The installed command `incident-triage` is also available. No `PYTHONPATH` setup is required.

## Architecture

```mermaid
flowchart LR
    A[Ticket and conversation] --> B[Classify]
    B --> R[Outage and security rules]
    R --> C[Runbook lookup]
    C --> D{{Policy routing}}
    D -->|P1 or security| E[Escalation result]
    D -->|Missing detail| F[Ask for information]
    D -->|Matched| G[Draft]
    G --> H{{Citation review}}
    H -->|Pass| I[Reply]
    H -->|Retry once| G
    H -->|Attempts exhausted| E
```

The bundled demo data and prompts live in `src/triage_agent/resources/`. Root `data/` and `prompts/` (where present) preserve the original fixtures; use the environment overrides to point at those when editing them.

## Explore the code

| Location | Purpose |
|---|---|
| `src/triage_agent/` | Application logic and command line interface |
| `tests/` | Behavior and regression checks |
| `docs/design-notes.md` | Design choices, original implementation notes and limits |
| `docs/demo-output.txt` | Output captured from a verified offline run |
| `.github/workflows/ci.yml` | Automated lint, tests, package build and demo |

## Verified offline results

These use the rule-based stand-in, not an AI model.

| Metric | Main set | Blind set |
|---|---|---|
| Tickets | 18 | 22 |
| Category accuracy | 0.944 | 0.409 |
| Route accuracy | 1.000 | 0.591 |
| Risky tickets sent to a person | 6 / 6 | 3 / 12 |
| Ordinary tickets sent to a person by mistake | 0 / 12 | 0 / 10 |

The main set was used while writing the rules, so its scores are flattering. The blind set was written afterwards and the rules were not adjusted to it. It is the baseline a live model has to beat. Please do not tune the rules or prompts against it.

The one category miss in the main set is a VPN ticket that mentions a login. It still finds the right runbook. All 55 tests pass.

To score your own labelled tickets, use the same format as `data/eval_cases.jsonl`:

```bash
python -m triage_agent.evals --blind
python -m triage_agent.evals --cases my_tickets.jsonl
```

## Test it with live models

This runs everything on your own computer with [Ollama](https://ollama.com). No ticket text leaves it.

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
ollama pull qwen3-embedding:0.6b
python -m pip install -e ".[openai]"
python -m triage_agent.benchmark
```

The command compares both embedding models, tunes the match score on the main set and then runs the chat model on both sets with the same settings. It saves the scores, every miss and every reply in `results/`. The blind sets are never used to choose a model or a setting.

**Live scores have not been measured yet.** The path is tested against a small stand-in server only.

To use the agent with these models, copy the Ollama block from `.env.example` to `.env`. `LLM_BASE_URL` and `EMBEDDINGS_BASE_URL` accept any server with an OpenAI-compatible API, so an EU host is a settings change. `OPENAI_API_KEY` is not sent to those servers.

## Known gaps

- **German is only partly covered offline.** German tickets find the right runbook, but the drafted steps stay in the language of the runbook. The prompt asks a live model to reply in the language of the ticket, which is untested.
- **The safety rules are a backstop, not full coverage.** They catch common English and German wordings. On the blind set above, offline, they caught 3 of 12 risky tickets. Unusual wording needs a live AI model, which has not been tested yet.
- **No help desk connection.** Tickets go in and results come out through the command line.

## Configuration and scope

Defaults run offline using a deterministic stub, which is not a language model. Copy `.env.example` to `.env` in the working directory to configure a provider. Existing environment variables take precedence. Runbook search comes from [runbook-rag](https://github.com/Darpen24/runbook-rag), which pip installs from GitHub, so Git has to be installed. `MIN_MATCH_SCORE` depends on the embedding model. Install a provider extra with `pip install -e ".[openai]"` or `pip install -e ".[anthropic]"`. Live providers were not validated and require your own credentials.

Set `RUNBOOK_DIR` and `PROMPT_DIR` for custom resources. Conversation state exists only within the same graph instance; separate CLI invocations do not retain a conversation. Escalation produces a routing result; there is no external ticketing or notification integration. The citation check does not verify factual correctness.

Demo metrics describe a small synthetic fixture, not production performance. See the captured output and design notes before interpreting results.

## Development

```bash
ruff check .
python -m pytest -q
python -m build
```

## Related repositories

- [runbook-rag](https://github.com/Darpen24/runbook-rag): answers questions from runbooks and cites its sources
- [service-ops-data-platform](https://github.com/Darpen24/service-ops-data-platform): ticket, SLA and team reporting tables

See [contributing](CONTRIBUTING.md) and [security](SECURITY.md). Licensed under [MIT](LICENSE).
