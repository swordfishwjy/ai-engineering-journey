"""Session stores. The service only sees the Protocol, so swapping storage touches one line."""

import asyncio
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from typing import Protocol

from .models import Session


class SessionStore(Protocol):
    async def get(self, sid: str) -> Session | None: ...
    async def save(self, s: Session) -> None: ...
    async def delete(self, sid: str) -> None: ...


class InMemoryStore:
    """dict keyed by session_id. Lost on restart; per process only."""

    def __init__(self) -> None:
        self._data: dict[str, Session] = {}

    async def get(self, sid: str) -> Session | None:
        return self._data.get(sid)

    async def save(self, s: Session) -> None:
        self._data[s.id] = s

    async def delete(self, sid: str) -> None:
        self._data.pop(sid, None)


class SqliteStore:
    """One JSON row per session. sqlite3 is blocking -> every call runs in a worker thread."""

    def __init__(self, path: str) -> None:
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at REAL NOT NULL)"
            )

    def _get(self, sid: str) -> Session | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT data FROM sessions WHERE id = ?", (sid,)).fetchone()
        return Session.from_dict(json.loads(row[0])) if row else None

    def _save(self, s: Session) -> None:
        # `closing` closes the connection; `with db:` wraps the write in a transaction (commit/rollback).
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO sessions (id, data, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
                (s.id, json.dumps(asdict(s), ensure_ascii=False), time.time()),
            )

    def _delete(self, sid: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM sessions WHERE id = ?", (sid,))

    async def get(self, sid: str) -> Session | None:
        return await asyncio.to_thread(self._get, sid)

    async def save(self, s: Session) -> None:
        await asyncio.to_thread(self._save, s)

    async def delete(self, sid: str) -> None:
        await asyncio.to_thread(self._delete, sid)
