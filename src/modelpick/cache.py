"""SQLite cache of model outputs so re-runs don't burn free quota."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class Cache:
    def __init__(self, path: str | Path = ".modelpick/cache.sqlite", ttl_days: float = 7) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_days * 86400
        self.db = sqlite3.connect(self.path)
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (k TEXT PRIMARY KEY, v TEXT, ts REAL)")

    @staticmethod
    def key(ref: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> str:
        blob = json.dumps([ref, messages, params], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, k: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT v, ts FROM calls WHERE k=?", (k,)).fetchone()
        if not row or time.time() - row[1] > self.ttl:
            return None
        return json.loads(row[0])

    def put(self, k: str, v: dict[str, Any]) -> None:
        self.db.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?)", (k, json.dumps(v), time.time()))
        self.db.commit()

    def close(self) -> None:
        self.db.close()
