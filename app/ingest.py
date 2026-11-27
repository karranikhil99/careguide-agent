"""Ingest MedlinePlus health topics into the vector store.

Uses the public MedlinePlus Web Service (https://medlineplus.gov/about/developers/webservices/).
Respect its usage limit (85 requests per minute per IP); this script waits between calls.

Usage:
    python -m app.ingest                      # topics from evals/topics.txt
    python -m app.ingest --topics "asthma" "migraine"
"""

from __future__ import annotations

import argparse
import hashlib
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import requests

from app.text import chunk_text, strip_html

WS_URL = "https://wsearch.nlm.nih.gov/ws/query"
DEFAULT_TOPICS_FILE = Path(__file__).resolve().parent.parent / "evals" / "topics.txt"


@dataclass(frozen=True)
class Topic:
    title: str
    url: str
    summary: str


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    title: str
    url: str


def parse_health_topics(xml_text: str) -> list[Topic]:
    """Parse a MedlinePlus `db=healthTopics` search response into topics."""
    root = ET.fromstring(xml_text)
    topics: list[Topic] = []
    for doc in root.iter("document"):
        fields = {c.get("name"): (c.text or "") for c in doc.findall("content")}
        title = strip_html(fields.get("title", ""))
        summary = strip_html(fields.get("FullSummary", ""))
        url = doc.get("url", "")
        if title and summary and url:
            topics.append(Topic(title=title, url=url, summary=summary))
    return topics


def topics_to_chunks(topics: list[Topic], max_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for topic in topics:
        for i, piece in enumerate(chunk_text(topic.summary, max_chars=max_chars, overlap=overlap)):
            digest = hashlib.sha1(f"{topic.url}#{i}".encode()).hexdigest()[:16]
            # Prefix the title so each chunk is self-describing for retrieval.
            chunks.append(
                Chunk(id=digest, text=f"{topic.title}\n\n{piece}", title=topic.title, url=topic.url)
            )
    return chunks


def fetch_topics(term: str, retmax: int = 3, timeout: float = 20.0) -> list[Topic]:
    resp = requests.get(
        WS_URL,
        params={"db": "healthTopics", "term": term, "retmax": retmax},
        timeout=timeout,
        headers={"User-Agent": "careguide-agent/0.1 (portfolio project)"},
    )
    resp.raise_for_status()
    return parse_health_topics(resp.text)


def load_topic_terms(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def ingest(terms: list[str], retmax: int = 3, pause_s: float = 1.0) -> int:
    from app.store import VectorStore  # imported lazily so parsing works without chromadb

    store = VectorStore.from_settings()
    seen: dict[str, Topic] = {}
    for n, term in enumerate(terms, 1):
        try:
            for topic in fetch_topics(term, retmax=retmax):
                seen.setdefault(topic.url, topic)
            print(f"[{n}/{len(terms)}] {term}: {len(seen)} unique topics so far")
        except requests.RequestException as exc:
            print(f"[{n}/{len(terms)}] {term}: FAILED ({exc})")
        time.sleep(pause_s)
    chunks = topics_to_chunks(list(seen.values()))
    store.upsert(chunks)
    print(f"Stored {len(chunks)} chunks from {len(seen)} topics in collection '{store.name}'.")
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--topics", nargs="*", help="Search terms. Defaults to evals/topics.txt")
    parser.add_argument("--retmax", type=int, default=3, help="Results per search term")
    args = parser.parse_args()
    terms = args.topics or load_topic_terms(DEFAULT_TOPICS_FILE)
    ingest(terms, retmax=args.retmax)


if __name__ == "__main__":
    main()
