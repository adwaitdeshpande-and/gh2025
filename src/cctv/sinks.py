"""Event sinks for JSONL and SQLite persistence."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

LOGGER = logging.getLogger(__name__)


class Sinks:
    """Writes events to disk in JSONL and SQLite formats."""

    def __init__(
        self,
        out_dir: str,
        db_path: Optional[str] = None,
        write_jsonl: bool = True,
        write_db: bool = True,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / "events.jsonl"
        self.db_path = Path(db_path) if db_path else self.out_dir / "events.db"
        self.enable_jsonl = write_jsonl
        self.enable_db = write_db
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        if self.enable_db:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    type TEXT,
                    payload TEXT
                )
                """
            )
            self._conn.commit()
        LOGGER.info("Event sinks ready at %s", self.out_dir)

    def write_event(self, event: Dict[str, Any]) -> None:
        if not event:
            return
        payload = dict(event)
        ts = float(payload.get("t", time.time()))
        event_type = str(payload.get("type", "event"))
        payload["t"] = ts
        payload["type"] = event_type
        line = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            if self.enable_jsonl:
                with self.jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            if self.enable_db and self._conn is not None:
                self._conn.execute(
                    "INSERT INTO events(ts, type, payload) VALUES (?, ?, ?)",
                    (ts, event_type, line),
                )
                self._conn.commit()
        LOGGER.debug("Persisted event %s", event_type)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
