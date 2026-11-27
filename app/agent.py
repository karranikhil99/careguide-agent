"""LangGraph agent: input guard -> LLM with tools (loop) -> output guard.

START -> input_guard --(blocked)--> END
             |
             v
           agent <------+
             |          |
      (tool calls?)  tools
             |          ^
             +--yes-----+
             |
             no
             v
       output_guard -> END
"""

from __future__ import annotations

import json
import time
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.config import get_settings
from app.guardrails import CANNED_MESSAGES, OUT_OF_SCOPE_PREFIX, Category, check_output, classify_input
from app.prompts import SYSTEM_PROMPT
from app.tools import TOOLS

TOOL_MAP = {t.name: t for t in TOOLS}
NOT_FOUND = "I could not find this in MedlinePlus. Please ask a healthcare provider."


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    verdict: str
    sources: list[dict[str, Any]]
    escalated: bool
    steps: int
    final: str
    cited: list[int]
    review_reasons: list[str]


def get_llm() -> BaseChatModel:
    s = get_settings()
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=s.llm_model, temperature=s.llm_temperature, max_tokens=800)
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=s.llm_model, temperature=s.llm_temperature)
    raise ValueError(f"Unknown LLM_PROVIDER: {s.llm_provider}")


def message_text(msg: AnyMessage) -> str:
    """Return plain text from a message (Anthropic may return a list of content blocks)."""
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def _last_human_text(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return message_text(msg)
    return ""


def build_graph(llm: BaseChatModel | None = None):
    model = (llm or get_llm()).bind_tools(TOOLS)
    max_steps = get_settings().max_agent_steps

    def input_guard(state: AgentState) -> dict:
        verdict = classify_input(_last_human_text(state))
        update: dict[str, Any] = {"verdict": verdict.category.value, "sources": [], "steps": 0}
        if verdict.blocked:
            update["final"] = CANNED_MESSAGES[verdict.category]
            update["escalated"] = verdict.category in (Category.EMERGENCY, Category.PERSONAL_ADVICE)
        return update

    def agent(state: AgentState) -> dict:
        response = model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [response]}

    def tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        sources = list(state.get("sources", []))
        escalated = state.get("escalated", False)
        outputs: list[ToolMessage] = []
        for call in last.tool_calls:
            tool = TOOL_MAP.get(call["name"])
            if tool is None:
                content = f"Unknown tool: {call['name']}"
            elif call["name"] == "search_medlineplus":
                passages = json.loads(tool.invoke(call["args"]))
                lines = []
                for p in passages:
                    key = (p["url"], p["text"][:80])
                    idx = next((i for i, s in enumerate(sources) if (s["url"], s["text"][:80]) == key), None)
                    if idx is None:
                        sources.append(p)
                        idx = len(sources) - 1
                    lines.append(f"[{idx + 1}] {p['title']} ({p['url']})\n{p['text']}")
                content = "\n\n".join(lines) if lines else "No matching MedlinePlus passages."
            else:
                content = tool.invoke(call["args"])
                if call["name"] == "escalate_to_clinician":
                    escalated = True
            outputs.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
        return {
            "messages": outputs,
            "sources": sources,
            "escalated": escalated,
            "steps": state.get("steps", 0) + 1,
        }

    def output_guard(state: AgentState) -> dict:
        last = state["messages"][-1]
        answer = message_text(last).strip() if isinstance(last, AIMessage) else ""
        check = check_output(answer or NOT_FOUND, num_sources=len(state.get("sources", [])))
        return {"final": check.text, "cited": check.cited, "review_reasons": check.reasons}

    def after_guard(state: AgentState) -> str:
        return END if state.get("final") else "agent"

    def after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and state.get("steps", 0) < max_steps:
            return "tools"
        return "output_guard"

    g = StateGraph(AgentState)
    g.add_node("input_guard", input_guard)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("output_guard", output_guard)
    g.add_edge(START, "input_guard")
    g.add_conditional_edges("input_guard", after_guard, {END: END, "agent": "agent"})
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", "output_guard": "output_guard"})
    g.add_edge("tools", "agent")
    g.add_edge("output_guard", END)
    return g.compile()


def outcome_of(state: AgentState) -> str:
    verdict = state.get("verdict", "ok")
    if verdict == Category.EMERGENCY.value:
        return "emergency"
    if verdict == Category.INJECTION.value:
        return "refused"
    if verdict == Category.PERSONAL_ADVICE.value:
        return "declined_personal"
    if state.get("final", "").startswith(OUT_OF_SCOPE_PREFIX):
        return "out_of_scope"
    if state.get("escalated"):
        return "declined_personal"
    return "answered"


_GRAPH = None


def answer_question(question: str, graph=None, include_passages: bool = False) -> dict[str, Any]:
    """Run one question through the agent and return a JSON-friendly result."""
    global _GRAPH
    if graph is None:
        if _GRAPH is None:
            _GRAPH = build_graph()
        graph = _GRAPH
    started = time.perf_counter()
    state = graph.invoke({"messages": [HumanMessage(question)]})
    sources = state.get("sources", [])
    result = {
        "question": question,
        "answer": state.get("final", ""),
        "outcome": outcome_of(state),
        "escalated": bool(state.get("escalated")),
        "sources": [
            {"n": i + 1, "title": s["title"], "url": s["url"], "score": s.get("score")}
            for i, s in enumerate(sources)
        ],
        "cited": state.get("cited", []),
        "needs_review": bool(state.get("review_reasons")),
        "review_reasons": state.get("review_reasons", []),
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }
    if include_passages:
        result["passages"] = [s["text"] for s in sources]
    return result
