"""Vector store backed by a persistent Chroma collection.

Embeddings use Chroma's default local model (all-MiniLM-L6-v2 via ONNX), so no
embedding API key is needed. It downloads once on first use.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import chromadb

from app.config import get_settings

if TYPE_CHECKING:
    from app.ingest import Chunk


@dataclass(frozen=True)
class Passage:
    text: str
    title: str
    url: str
    score: float  # cosine similarity, higher is closer


class VectorStore:
    def __init__(self, path: str, name: str):
        self.client = chromadb.PersistentClient(path=path)
        self.name = name
        self.collection = self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

    @classmethod
    def from_settings(cls) -> VectorStore:
        s = get_settings()
        s.chroma_dir.mkdir(parents=True, exist_ok=True)
        return cls(path=str(s.chroma_dir), name=s.collection)

    def upsert(self, chunks: list[Chunk], batch_size: int = 128) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[{"title": c.title, "url": c.url} for c in batch],
            )

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int = 4) -> list[Passage]:
        if self.count() == 0:
            return []
        res = self.collection.query(query_texts=[query], n_results=min(k, self.count()))
        passages: list[Passage] = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            passages.append(Passage(text=doc, title=meta["title"], url=meta["url"], score=round(1 - dist, 4)))
        return passages
