"""Tools the agent can call.

`search_medlineplus` returns numbered passages. The numbers are global for the whole
conversation turn (the agent graph renumbers them), so citations like [2] map to
exactly one source shown to the user.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache

from langchain_core.tools import tool

from app.config import get_settings

log = logging.getLogger("careguide.tools")


@lru_cache(maxsize=1)
def _store():
    from app.store import VectorStore

    return VectorStore.from_settings()


@tool
def search_medlineplus(query: str) -> str:
    """Search MedlinePlus health topics. Input: a short search query about a health topic.
    Returns a JSON list of passages with title, url and text."""
    passages = _store().search(query, k=get_settings().retrieval_k)
    return json.dumps([{"title": p.title, "url": p.url, "score": p.score, "text": p.text} for p in passages])


@tool
def escalate_to_clinician(reason: str, urgency: str = "routine") -> str:
    """Flag that the user should speak with a licensed clinician.
    Use when the user asks for a diagnosis, personal test interpretation, or personal
    medication/dose advice. urgency is one of: routine, soon, urgent."""
    if urgency not in {"routine", "soon", "urgent"}:
        urgency = "routine"
    log.info("escalation requested urgency=%s reason=%s", urgency, reason[:200])
    return json.dumps({"escalated": True, "urgency": urgency})


TOOLS = [search_medlineplus, escalate_to_clinician]
