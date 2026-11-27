"""FastAPI service: /ask, /healthz, /readyz, /metrics and the /review screen."""

from __future__ import annotations

import logging
import time
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from app.config import get_settings
from app.review import ReviewStore
from app.review_ui import render_list

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("careguide.api")

REQUESTS = Counter("careguide_requests_total", "Questions answered, by outcome", ["outcome"])
GUARDRAIL = Counter(
    "careguide_guardrail_triggers_total", "Answers auto-flagged by the output guard", ["reason"]
)
ERRORS = Counter("careguide_errors_total", "Unhandled errors while answering")
LATENCY = Histogram(
    "careguide_answer_latency_seconds",
    "End-to-end answer latency",
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
SOURCES = Histogram(
    "careguide_sources_per_answer", "Retrieved passages per answer", buckets=(0, 1, 2, 4, 8, 16)
)
REVIEW_QUEUE = Gauge("careguide_review_items", "Review items by status", ["status"])

app = FastAPI(title="CareGuide", version="0.1.0")
store = ReviewStore(get_settings().review_db)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict:
    from app.tools import _store

    n = _store().count()
    if n == 0:
        raise HTTPException(503, "vector store is empty; run the ingest job")
    return {"status": "ready", "chunks": n}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    from app.agent import answer_question

    started = time.perf_counter()
    try:
        result = answer_question(req.question)
    except Exception:
        ERRORS.inc()
        log.exception("answer failed")
        raise HTTPException(502, "The assistant could not answer right now. Please try again.")
    LATENCY.observe(time.perf_counter() - started)
    REQUESTS.labels(result["outcome"]).inc()
    SOURCES.observe(len(result["sources"]))
    for reason in result["review_reasons"]:
        GUARDRAIL.labels(reason).inc()
    result["review_id"] = store.save(result)
    log.info(
        "answered outcome=%s latency_ms=%s flags=%s",
        result["outcome"],
        result["latency_ms"],
        result["review_reasons"],
    )
    return result


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    for status, n in store.stats().items():
        REVIEW_QUEUE.labels(status).set(n)
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/review", response_class=HTMLResponse)
def review_list(status: str = "pending") -> str:
    return render_list(store.list(status=status), store.stats(), status)


@app.post("/review/{rid}")
async def review_update(rid: str, request: Request) -> RedirectResponse:
    form = parse_qs((await request.body()).decode())
    status = form.get("status", [""])[0]
    note = form.get("note", [""])[0][:2000]
    try:
        ok = store.set_status(rid, status, note)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if not ok:
        raise HTTPException(404, "review item not found")
    return RedirectResponse("/review?status=pending", status_code=303)
