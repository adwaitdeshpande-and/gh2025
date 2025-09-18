"""SQLite helpers used by the FastAPI service."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class DB:
    """Light-weight wrapper for querying the events SQLite database."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def events(self, type: Optional[str] = None, since: Optional[float] = None) -> List[Dict[str, Any]]:
        """Fetch events optionally filtered by type and timestamp."""

        if not self.path.exists():
            return []

        query = "SELECT ts, type, payload FROM events"
        clauses: List[str] = []
        params: List[Any] = []
        if type:
            clauses.append("type = ?")
            params.append(type)
        if since is not None:
            clauses.append("ts >= ?")
            params.append(since)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY ts DESC"

        with self._connect() as conn:
            cursor = conn.execute(query, params)
            rows = cursor.fetchall()

        events: List[Dict[str, Any]] = []
        for row in rows:
            payload = row["payload"]
            data: Dict[str, Any] = {}
            if payload:
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    data = {"payload": payload}
            data.setdefault("type", row["type"])
            data.setdefault("t", row["ts"])
            events.append(data)
        return events
