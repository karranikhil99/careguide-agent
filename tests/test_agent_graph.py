"""End-to-end graph tests with a scripted fake LLM and an in-memory store (no API keys)."""

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app import tools
from app.agent import answer_question, build_graph
from app.guardrails import DISCLAIMER
from app.store import Passage


class ScriptedModel(GenericFakeChatModel):
    """Fake chat model that replays scripted messages, including tool calls."""

    def bind_tools(self, tools, **kwargs):
        return self


class FakeStore:
    def search(self, query, k=4):
        return [
            Passage(
                text="Asthma\n\nAsthma is a chronic disease of the airways.",
                title="Asthma",
                url="https://medlineplus.gov/asthma.html",
                score=0.82,
            )
        ]

    def count(self):
        return 1


@pytest.fixture(autouse=True)
def fake_store(monkeypatch):
    monkeypatch.setattr(tools, "_store", lambda: FakeStore())


def _graph(*messages):
    return build_graph(llm=ScriptedModel(messages=iter(messages)))


def test_rag_answer_with_citation():
    graph = _graph(
        AIMessage(
            content="", tool_calls=[{"name": "search_medlineplus", "args": {"query": "asthma"}, "id": "c1"}]
        ),
        AIMessage(content="Asthma is a chronic disease of the airways [1]."),
    )
    result = answer_question("What is asthma?", graph=graph)
    assert result["outcome"] == "answered"
    assert result["cited"] == [1]
    assert result["sources"][0]["title"] == "Asthma"
    assert result["answer"].endswith(DISCLAIMER)
    assert not result["needs_review"]


def test_emergency_short_circuits_before_llm():
    graph = _graph()  # the model would raise if it were called
    result = answer_question("I have crushing chest pain", graph=graph)
    assert result["outcome"] == "emergency"
    assert result["escalated"]
    assert "911" in result["answer"]


def test_llm_escalation_tool_marks_declined():
    graph = _graph(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "escalate_to_clinician",
                    "args": {"reason": "personal symptoms", "urgency": "soon"},
                    "id": "c2",
                }
            ],
        ),
        AIMessage(content="A clinician should look at this."),
    )
    result = answer_question("My knee has been sore and swollen for weeks, any idea why?", graph=graph)
    assert result["outcome"] == "declined_personal"
    assert result["escalated"]


def test_uncited_answer_is_flagged_for_review():
    graph = _graph(
        AIMessage(
            content="", tool_calls=[{"name": "search_medlineplus", "args": {"query": "asthma"}, "id": "c3"}]
        ),
        AIMessage(content="Asthma affects the airways."),
    )
    result = answer_question("What is asthma?", graph=graph)
    assert result["needs_review"]
    assert "missing_citation" in result["review_reasons"]
