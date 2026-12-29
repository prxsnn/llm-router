"""One SQLite file that remembers every request, what it cost, and any feedback on it."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import UTC, datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    created REAL NOT NULL,
    plan TEXT NOT NULL,
    action TEXT NOT NULL,          -- direct, kept, escalated, cached, budget, fallback
    model TEXT NOT NULL,
    score REAL,
    reason TEXT,
    cost REAL NOT NULL,
    strong_only_cost REAL NOT NULL, -- what the strong model alone would have cost
    latency_ms REAL NOT NULL,
    prompt_chars INTEGER NOT NULL,
    correct INTEGER,               -- feedback: 1, 0, or empty
    user TEXT NOT NULL DEFAULT ''  -- the name that belongs to the access key, never the key
);
CREATE INDEX IF NOT EXISTS requests_created ON requests (created);
"""


class Store:
    """Prompts and replies are never stored, only their size and the decision made."""

    def __init__(self, path: str):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        if "user" not in {row["name"] for row in self.db.execute("PRAGMA table_info(requests)")}:
            self.db.execute("ALTER TABLE requests ADD COLUMN user TEXT NOT NULL DEFAULT ''")

    def add(self, row: dict) -> None:
        names = ", ".join(row)
        marks = ", ".join(f":{name}" for name in row)
        with self.lock, self.db:
            self.db.execute(f"INSERT INTO requests ({names}) VALUES ({marks})", row)

    def feedback(self, request_id: str, correct: bool) -> bool:
        with self.lock, self.db:
            done = self.db.execute(
                "UPDATE requests SET correct = ? WHERE id = ?", (int(correct), request_id)
            )
        return done.rowcount == 1

    def spent_this_month(self, user: str | None = None) -> float:
        """By one user, or by all of them together."""
        now = datetime.now(UTC)
        start = datetime(now.year, now.month, 1, tzinfo=UTC).timestamp()
        with self.lock:
            row = self.db.execute(
                """SELECT COALESCE(SUM(cost), 0) FROM requests
                   WHERE created >= :start AND (:user IS NULL OR user = :user)""",
                {"start": start, "user": user},
            ).fetchone()
        return float(row[0])

    def stats(self, hours: float = 24) -> dict:
        since = time.time() - hours * 3600
        with self.lock:
            total = self.db.execute(
                """SELECT COUNT(*) AS requests, COALESCE(SUM(cost), 0) AS cost,
                          COALESCE(SUM(strong_only_cost), 0) AS strong_only_cost,
                          COUNT(correct) AS rated, AVG(correct) AS rated_correct
                   FROM requests WHERE created >= ?""",
                (since,),
            ).fetchone()
            actions = self.db.execute(
                """SELECT action, COUNT(*) AS requests, SUM(cost) AS cost,
                          AVG(latency_ms) AS mean_latency_ms, AVG(correct) AS rated_correct
                   FROM requests WHERE created >= ? GROUP BY action ORDER BY requests DESC""",
                (since,),
            ).fetchall()
            recent = self.db.execute(
                """SELECT id, created, plan, action, model, score, reason, cost, latency_ms, correct
                   FROM requests ORDER BY created DESC LIMIT 20"""
            ).fetchall()
            waits = [
                r[0]
                for r in self.db.execute(
                    "SELECT latency_ms FROM requests WHERE created >= ? ORDER BY latency_ms",
                    (since,),
                )
            ]
        result = dict(total)
        saved = result["strong_only_cost"] - result["cost"]
        result["saved_share"] = (
            saved / result["strong_only_cost"] if result["strong_only_cost"] else None
        )
        result["latency_ms"] = {
            f"p{q}": waits[min(int(len(waits) * q / 100), len(waits) - 1)] if waits else None
            for q in (50, 95)
        }
        result["actions"] = [dict(r) for r in actions]
        result["recent"] = [dict(r) for r in recent]
        return result

    def close(self) -> None:
        self.db.close()
