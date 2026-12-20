"""A small persistent key-value cache backed by SQLite.

Used to cache LLM generations (deterministic decoding makes reruns free and
reproducible) and support-judge verdicts. Keys are SHA-256 hashes of a
canonical JSON payload, so any change to the model, prompt or decoding
parameters produces a different key.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


def stable_hash(payload: Any) -> str:
    """SHA-256 of the canonical JSON encoding of ``payload``."""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class SQLiteCache:
    """Thread-safe JSON value cache. ``path=None`` keeps everything in memory."""

    def __init__(self, path: str | Path | None, namespace: str = "default") -> None:
        self.namespace = namespace
        if path is None:
            target = ":memory:"
        else:
            directory = Path(path)
            directory.mkdir(parents=True, exist_ok=True)
            target = str(directory / "cache.sqlite")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (namespace TEXT, key TEXT, value TEXT, PRIMARY KEY (namespace, key))"
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM cache WHERE namespace = ? AND key = ?", (self.namespace, key)
            ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def set(self, key: str, value: Any) -> None:
        encoded = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache (namespace, key, value) VALUES (?, ?, ?)",
                (self.namespace, key, encoded),
            )
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            (count,) = self._conn.execute(
                "SELECT COUNT(*) FROM cache WHERE namespace = ?", (self.namespace,)
            ).fetchone()
        return int(count)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
