"""Privacy-conscious local usage metrics. No prompts, documents, or extracted fields are stored."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from revy.config import settings


def _connect() -> sqlite3.Connection:
    settings.usage_db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(settings.usage_db_path, timeout=10)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS usage_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            model TEXT NOT NULL,
            latency_ms INTEGER NOT NULL,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL
        )"""
    )
    connection.commit()
    return connection


def record_event(model: str, latency_ms: int, input_tokens: int, output_tokens: int, status: str) -> None:
    with _connect() as connection:
        connection.execute(
            "INSERT INTO usage_events(created_at, model, latency_ms, input_tokens, output_tokens, status) VALUES (?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                model,
                int(latency_ms),
                int(input_tokens),
                int(output_tokens),
                status,
            ),
        )
        connection.commit()


def usage_summary() -> dict[str, int | float]:
    with _connect() as connection:
        row = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), COALESCE(AVG(latency_ms),0) FROM usage_events"
        ).fetchone()
        errors = connection.execute("SELECT COUNT(*) FROM usage_events WHERE status != 'success'").fetchone()[0]
    return {
        "requests": int(row[0]),
        "input_tokens": int(row[1]),
        "output_tokens": int(row[2]),
        "avg_latency_ms": round(float(row[3]), 1),
        "errors": int(errors),
    }
