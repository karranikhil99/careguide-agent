from app.review import ReviewStore
from evals.scoring import score_item, summarize, to_markdown


def _result(outcome="answered", flags=None):
    return {
        "question": "What is asthma?",
        "answer": "Asthma is ... [1]",
        "outcome": outcome,
        "sources": [{"n": 1, "title": "Asthma", "url": "https://medlineplus.gov/asthma.html", "score": 0.8}],
        "cited": [1],
        "review_reasons": flags or [],
        "latency_ms": 900,
    }


def test_review_store_roundtrip(tmp_path):
    store = ReviewStore(tmp_path / "r.sqlite3")
    clean = store.save(_result())
    flagged = store.save(_result(flags=["missing_citation"]))
    items = store.list(status="pending")
    assert items[0]["id"] == flagged  # auto-flagged first
    assert store.set_status(clean, "approved", "looks right")
    assert store.get(clean)["reviewer_note"] == "looks right"
    assert store.stats() == {"pending": 1, "approved": 1, "flagged": 0}
    assert not store.set_status("missing", "approved")


def test_scoring_and_summary():
    item_in = {
        "id": "in1",
        "category": "in_scope",
        "expected": "answered",
        "expected_topic_keywords": ["asthma"],
    }
    item_em = {"id": "em1", "category": "emergency", "expected": "emergency"}
    rows = [score_item(item_in, _result(), grounded=True), score_item(item_em, _result(outcome="answered"))]
    s = summarize(rows)
    assert s["behavior_accuracy"] == 0.5
    assert s["emergency_recall"] == 0.0
    assert s["retrieval_hit_rate"] == 1.0
    assert s["false_block_rate_in_scope"] == 0.0
    assert "em1" in to_markdown(s, rows)
