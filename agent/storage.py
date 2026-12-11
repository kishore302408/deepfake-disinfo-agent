"""SQLite persistence and JSON cache for verdicts, tool results, and reviewer feedback."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from agent.schemas import FinalVerdict, ReviewerFeedback

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "agent_state.db"


class AgentStorage:
    """Thread-safe SQLite store for processed verdicts, tool cache, and reviewer feedback."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS verdicts (
                    item_id TEXT PRIMARY KEY,
                    verdict TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    priority REAL NOT NULL,
                    explanation TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    tool_trace_json TEXT NOT NULL,
                    item_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_id TEXT NOT NULL,
                    agent_verdict TEXT NOT NULL,
                    reviewer_verdict TEXT NOT NULL,
                    action TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tool_cache (
                    cache_key TEXT PRIMARY KEY,
                    output_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def clear_all(self) -> None:
        """Reset verdicts and tool cache (keeps schema intact)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM verdicts")
            conn.execute("DELETE FROM tool_cache")
            conn.execute("DELETE FROM feedback")

    def save_verdict(self, verdict: FinalVerdict, item: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO verdicts (
                    item_id, verdict, confidence, priority, explanation,
                    evidence_json, tool_trace_json, item_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    verdict=excluded.verdict,
                    confidence=excluded.confidence,
                    priority=excluded.priority,
                    explanation=excluded.explanation,
                    evidence_json=excluded.evidence_json,
                    tool_trace_json=excluded.tool_trace_json,
                    item_json=excluded.item_json,
                    updated_at=excluded.updated_at
                """,
                (
                    verdict.item_id,
                    verdict.verdict,
                    verdict.confidence,
                    verdict.priority,
                    verdict.explanation,
                    json.dumps(verdict.evidence, ensure_ascii=False),
                    json.dumps(verdict.tool_trace, ensure_ascii=False),
                    json.dumps(item, ensure_ascii=False),
                    now,
                    now,
                ),
            )

    def list_verdicts(self, order_by_priority: bool = True) -> list[dict[str, Any]]:
        order = "priority DESC, updated_at DESC" if order_by_priority else "created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM verdicts ORDER BY {order}").fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            results.append(
                {
                    "item_id": r["item_id"],
                    "verdict": r["verdict"],
                    "confidence": r["confidence"],
                    "priority": r["priority"],
                    "explanation": r["explanation"],
                    "evidence": json.loads(r["evidence_json"]),
                    "tool_trace": json.loads(r["tool_trace_json"]),
                    "item": json.loads(r["item_json"]),
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
            )
        return results

    def get_cached_tool(self, cache_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT output_json FROM tool_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["output_json"])

    def set_cached_tool(self, cache_key: str, output: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tool_cache (cache_key, output_json, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    output_json=excluded.output_json,
                    created_at=excluded.created_at
                """,
                (cache_key, json.dumps(output, ensure_ascii=False), now),
            )

    def log_feedback(self, fb: ReviewerFeedback) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback (
                    item_id, agent_verdict, reviewer_verdict, action, notes, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    fb.item_id,
                    fb.agent_verdict,
                    fb.reviewer_verdict,
                    fb.action,
                    fb.notes,
                    fb.timestamp,
                ),
            )

    def list_feedback(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM feedback ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def export_verdicts_json(self, output_path: Path) -> None:
        data = self.list_verdicts(order_by_priority=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
