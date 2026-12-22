# Incident Triage Agent

A small LangGraph agent that triages IT service desk tickets. It uses LangChain for
prompts, output parsing, tools, callbacks and model providers, and LangGraph for the
workflow, routing and conversation state.

It is a reference implementation that runs on made-up tickets and runbooks. It has not been
deployed for a client.

## What it does

1. **classify**: a model returns a category, a severity (P1 to P3) and a `needs_info` flag.
   The answer is parsed into a Pydantic object.
2. **lookup**: a LangChain tool searches the runbooks and returns the best match with a score.
3. **policy routing** (conditional edges):
   - security tickets and P1 severity go straight to **escalate**. Fixed rules in `rules.py`
     check the ticket text too and can only make the model's answer stricter
   - a vague ticket or a weak runbook match goes to **ask_info**
   - everything else goes to **draft**
4. **draft and review**: a model writes a short reply from the matched runbook. A guardrail
   checks that the reply cites the runbook id. If not, the graph loops back to draft once and
   then escalates to a person.
5. **conversation state**: a LangGraph checkpointer keeps messages per `thread_id`, so a
   follow up message on the same thread adds to the case instead of starting over.

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	classify(classify)
	lookup(lookup)
	draft(draft)
	finish(finish)
	escalate(escalate)
	ask_info(ask_info)
	__end__([<p>__end__</p>]):::last
	__start__ --> classify;
	classify --> lookup;
	draft -.-> escalate;
	draft -.-> finish;
	lookup -.-> ask_info;
	lookup -.-> draft;
	lookup -.-> escalate;
	ask_info --> __end__;
	escalate --> __end__;
	finish --> __end__;
	draft -.-> draft;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Other pieces

- **Provider switching and fallback** (`llm.py`): `LLM_PROVIDER` picks the model through
  LangChain's `init_chat_model`. Set `FALLBACK_PROVIDER` and a failed call falls back to a
  second model with `with_fallbacks`.
- **Usage tracking** (`usage.py`): a callback handler counts model calls, tokens and latency
  and can estimate cost from prices you set.
- **Versioned prompts** (`prompts/v1/`, `prompts/v2/`): change `PROMPT_VERSION` to compare prompt versions
  with the same eval set.
- **Eval harness** (`evals.py`): runs labelled tickets and reports category accuracy, route
  accuracy, tokens and latency.

## Run it

```bash
pip install -r requirements.txt
export PYTHONPATH=src            # Windows: set PYTHONPATH=src

python -m triage_agent "My VPN will not connect from home"
python -m triage_agent.evals
pytest
```

By default `LLM_PROVIDER=stub`, a small rule-based model that is **not** a language model.
It lets the whole graph, the tests and the eval run offline with no API key. To use a real
model, copy `.env.example`, set `LLM_PROVIDER`, `LLM_MODEL` and the provider key, and install
the matching package (for example `langchain-openai` or `langchain-anthropic`).

## What was tested

- 50 unit tests cover routing, outages, security tickets, prompt injection, German tickets, the follow up on the same thread, thread isolation, the
  fallback model, the review loop, escalation after bad drafts and the usage tracker. They
  run with the stub model.
- The stub scores 17 of 18 on the category check in `data/eval_cases.jsonl`. It misses the
  ticket "VPN does not connect from home, it shows an error after the login" because it
  sees the word "login". I left that miss in on purpose: it shows the eval finding a
  real error. With the stub the numbers only check the plumbing.
- I have not run it against a live provider in this repository's tests. Run `pytest` and the
  eval with your own key before relying on any real model results.

## Limits and next steps

- Runbook search is keyword overlap. See the runbook-rag project for embedding search.
- The review guardrail only checks that the runbook id is cited. It does not check that the
  steps are correct.
- The tool is called by a graph node, not chosen by the model. A next step is letting the
  model pick tools with tool calling.
- Add tracing (for example LangSmith), a larger eval set and a human approval step.

The runbooks and tickets are made up for the demo.

> These are the original implementation notes. Use the main README for the current installation commands and docs/demo-output.txt for newly verified results.
