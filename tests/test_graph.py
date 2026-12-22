from typing import ClassVar

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatResult

from triage_agent.config import ROOT, Settings
from triage_agent.evals import run_eval
from triage_agent.graph import build_graph, triage
from triage_agent.llm import build_llm
from triage_agent.stub import RuleBasedStubModel
from triage_agent.usage import UsageTracker


@pytest.fixture()
def graph():
    return build_graph(Settings(provider="stub"))


def test_runbook_ticket_gets_draft_with_runbook_id(graph):
    result = triage(graph, "I forgot my password and cannot log in", thread_id="t1")
    assert result["route"] == "auto_reply"
    assert "RB-001" in result["reply"]


def test_p1_ticket_is_escalated(graph):
    result = triage(graph, "The email server is down for all users", thread_id="t2")
    assert result["severity"] == "P1"
    assert result["route"] == "escalate"


def test_vague_ticket_asks_for_more_information(graph):
    result = triage(graph, "it is broken please help", thread_id="t3")
    assert result["route"] == "ask_info"


def test_follow_up_on_same_thread_keeps_context(graph):
    first = triage(graph, "it is broken please help", thread_id="t4")
    assert first["route"] == "ask_info"
    second = triage(graph, "VPN does not connect from home, error after login", thread_id="t4")
    assert len(second["messages"]) == 2  # both messages were kept by the checkpointer
    assert second["route"] == "auto_reply"
    assert "RB-002" in second["reply"]


def test_threads_do_not_share_state(graph):
    triage(graph, "it is broken please help", thread_id="a")
    other = triage(graph, "I forgot my password", thread_id="b")
    assert len(other["messages"]) == 1


class FailingModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "failing"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise RuntimeError("provider is down")


def test_fallback_model_is_used_when_primary_fails():
    llm = FailingModel().with_fallbacks([RuleBasedStubModel()])
    graph = build_graph(Settings(provider="stub"), llm=llm)
    result = triage(graph, "I forgot my password and cannot log in", thread_id="f1")
    assert result["route"] == "auto_reply"


class ForgetfulDraftModel(RuleBasedStubModel):
    """Leaves out the runbook id on the first draft so the review step must send it back."""

    drafts: ClassVar[int] = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs)
        if "[TASK:draft]" in "\n".join(str(m.content) for m in messages):
            type(self).drafts += 1
            if type(self).drafts == 1:
                result.generations[0].message.content = "Please restart your laptop."
        return result


def test_review_loop_retries_the_draft_once():
    ForgetfulDraftModel.drafts = 0
    graph = build_graph(Settings(provider="stub"), llm=ForgetfulDraftModel())
    result = triage(graph, "I forgot my password and cannot log in", thread_id="r1")
    assert result["attempts"] == 2
    assert result["route"] == "auto_reply"
    assert "RB-001" in result["reply"]


class NeverCitesModel(RuleBasedStubModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs)
        if "[TASK:draft]" in "\n".join(str(m.content) for m in messages):
            result.generations[0].message.content = "Please restart your laptop."
        return result


def test_bad_drafts_end_in_escalation():
    graph = build_graph(Settings(provider="stub"), llm=NeverCitesModel())
    result = triage(graph, "I forgot my password and cannot log in", thread_id="r2")
    assert result["route"] == "escalate"


def test_usage_tracker_counts_calls_and_tokens(graph):
    tracker = UsageTracker()
    triage(graph, "I forgot my password and cannot log in", thread_id="u1", tracker=tracker)
    summary = tracker.summary()
    assert summary["llm_calls"] == 2  # classify and draft
    assert summary["input_tokens"] > 0


def test_real_provider_needs_a_model_name():
    with pytest.raises(ValueError):
        build_llm(Settings(provider="openai", model=None))


def test_eval_harness_runs_and_reports():
    report = run_eval(settings=Settings(provider="stub"), verbose=False)
    assert report["cases"] == 18
    assert 0 <= report["route_accuracy"] <= 1


def test_blind_set_has_no_false_alarms():
    cases = ROOT / "data" / "blind_cases.jsonl"
    report = run_eval(cases, Settings(provider="stub"), verbose=False)
    assert report["cases"] == 22
    assert report["false_alarms"] == "0/10"
