"""SQLite store for human-in-the-loop review of answers."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

STATUSES = ("pending", "approved", "flagged")

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    outcome TEXT NOT NULL,
    sources TEXT NOT NULL,
    auto_flags TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    reviewer_note TEXT NOT NULL DEFAULT '',
    reviewed_at REAL
);
CREATE INDEX IF NOT EXISTS idx_status ON interactions(status, created_at);
"""


class ReviewStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def save(self, result: dict[str, Any]) -> str:
        rid = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute(
                "INSERT INTO interactions (id, created_at, question, answer, outcome, sources, auto_flags)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    rid,
                    time.time(),
                    result["question"],
                    result["answer"],
                    result["outcome"],
                    json.dumps(result.get("sources", [])),
                    json.dumps(result.get("review_reasons", [])),
                ),
            )
        return rid

    def list(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT * FROM interactions"
        params: tuple = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        # Auto-flagged items first, then newest.
        query += " ORDER BY (auto_flags != '[]') DESC, created_at DESC LIMIT ?"
        with self._conn() as c:
            rows = c.execute(query, (*params, limit)).fetchall()
        return [self._row(r) for r in rows]

    def get(self, rid: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM interactions WHERE id = ?", (rid,)).fetchone()
        return self._row(row) if row else None

    def set_status(self, rid: str, status: str, note: str = "") -> bool:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        with self._conn() as c:
            cur = c.execute(
                "UPDATE interactions SET status = ?, reviewer_note = ?, reviewed_at = ? WHERE id = ?",
                (status, note, time.time(), rid),
            )
        return cur.rowcount == 1

    def stats(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT status, COUNT(*) AS n FROM interactions GROUP BY status").fetchall()
        out = {s: 0 for s in STATUSES}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["sources"] = json.loads(d["sources"])
        d["auto_flags"] = json.loads(d["auto_flags"])
        return d
