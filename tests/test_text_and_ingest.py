from pathlib import Path

import pytest

from app.ingest import parse_health_topics, topics_to_chunks
from app.text import chunk_text, strip_html

FIXTURE = Path(__file__).parent / "fixtures" / "medlineplus_sample.xml"


def test_strip_html_keeps_structure():
    out = strip_html("<p>Hello <b>world</b></p><ul><li>a</li><li>b &amp; c</li></ul>")
    assert out == "Hello world\n- a\n- b & c"


def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("short") == ["short"]
    assert chunk_text("   ") == []


def test_chunk_text_respects_max_and_covers_all_words():
    paras = [f"Paragraph {i} " + "word " * 60 for i in range(12)]
    chunks = chunk_text("\n\n".join(paras), max_chars=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    for i in range(12):
        assert any(f"Paragraph {i} " in c for c in chunks)


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=10, overlap=10)


def test_parse_health_topics_fixture():
    topics = parse_health_topics(FIXTURE.read_text())
    assert len(topics) == 1  # the empty-summary topic is skipped
    t = topics[0]
    assert t.title == "Example Topic"
    assert t.url == "https://medlineplus.gov/exampletopic.html"
    assert "- Point two & more" in t.summary


def test_chunks_are_titled_and_ids_stable():
    topics = parse_health_topics(FIXTURE.read_text())
    a, b = topics_to_chunks(topics), topics_to_chunks(topics)
    assert [c.id for c in a] == [c.id for c in b]
    assert a[0].text.startswith("Example Topic\n\n")
