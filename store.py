"""SQLite-backed persistent chat sessions and messages."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
"""


class ChatStore:
    """Thread-safe chat persistence so conversations survive app restarts."""

    def __init__(self, path: str = "chat_history.db") -> None:
        self.path = path
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=15)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def create_chat(self, title: str = "New chat") -> str:
        chat_id = uuid.uuid4().hex
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (chat_id, title, now, now),
            )
        return chat_id

    def list_chats(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM chats ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def chat_exists(self, chat_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return row is not None

    def get_title(self, chat_id: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT title FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return row["title"] if row else None

    def rename_chat(self, chat_id: str, title: str) -> None:
        title = " ".join((title or "").split())[:80] or "Untitled chat"
        with self._connect() as conn:
            conn.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))

    def delete_chat(self, chat_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    def delete_all_chats(self) -> List[str]:
        with self._connect() as conn:
            ids = [r["id"] for r in conn.execute("SELECT id FROM chats").fetchall()]
            conn.execute("DELETE FROM chats")
        return ids

    def add_message(
        self, chat_id: str, role: str, content: str, meta: Optional[Dict[str, Any]] = None
    ) -> int:
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages (chat_id, role, content, meta, created_at) VALUES (?, ?, ?, ?, ?)",
                (chat_id, role, content, json.dumps(meta or {}, ensure_ascii=False), now),
            )
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            return int(cur.lastrowid)

    def get_messages(self, chat_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, role, content, meta, created_at FROM messages WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
        out = []
        for r in rows:
            try:
                meta = json.loads(r["meta"] or "{}")
            except json.JSONDecodeError:
                meta = {}
            out.append(
                {"id": r["id"], "role": r["role"], "content": r["content"], "meta": meta,
                 "created_at": r["created_at"]}
            )
        return out

    def delete_message(self, message_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))

    def clear_messages(self, chat_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
